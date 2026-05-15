import argparse
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from ast import literal_eval
from typing import Optional

from flask import Flask, request, redirect, url_for
from rich import print

from web_agent_site.engine.engine import (
    load_products,
    init_search_engine,
    convert_web_app_string_to_var,
    get_top_n_product_from_keywords,
    get_product_per_page,
    map_action_to_html,
    END_BUTTON,
)
from web_agent_site.engine.goal import get_reward, get_goals
from web_agent_site.utils import (
    generate_mturk_code,
    setup_logger,
    DEFAULT_FILE_PATH,
    DEBUG_PROD_SIZE,
)

app = Flask(__name__)


@dataclass
class AppState:
    """All mutable server-wide state in one place (replaces 8 module-level globals)."""
    search_engine: object = None
    all_products: list = field(default_factory=list)
    product_item_dict: dict = field(default_factory=dict)
    product_prices: dict = field(default_factory=dict)
    attribute_to_asins: dict = field(default_factory=dict)
    goals: list = field(default_factory=list)
    weights: list = field(default_factory=list)
    user_sessions: dict = field(default_factory=dict)
    user_log_dir: Optional[Path] = None
    show_attrs: bool = False

    def is_ready(self) -> bool:
        return self.search_engine is not None

    def init(self):
        self.all_products, self.product_item_dict, self.product_prices, self.attribute_to_asins = \
            load_products(filepath=DEFAULT_FILE_PATH, num_products=DEBUG_PROD_SIZE)
        self.search_engine = init_search_engine(num_products=DEBUG_PROD_SIZE)
        self.goals = get_goals(self.all_products, self.product_prices)
        random.seed(233)
        random.shuffle(self.goals)
        self.weights = [g['weight'] for g in self.goals]


_state = AppState()


def _ensure_session(session_id: str):
    """Create a new session entry if this session_id is not yet known."""
    if session_id in _state.user_sessions:
        return
    if 'fixed' in session_id:
        goal_idx = int(session_id.split('_')[-1])
        goal = _state.goals[goal_idx]
    else:
        goal = random.choices(_state.goals, _state.weights)[0]
    _state.user_sessions[session_id] = {'goal': goal, 'done': False}
    if _state.user_log_dir is not None:
        setup_logger(session_id, _state.user_log_dir)


@app.route('/')
def home():
    return redirect(url_for('index', session_id='abc'))


@app.route('/<session_id>', methods=['GET', 'POST'])
def index(session_id):
    if not _state.is_ready():
        _state.init()

    _ensure_session(session_id)
    instruction_text = _state.user_sessions[session_id]['goal']['instruction_text']

    if request.method == 'POST' and 'search_query' in request.form:
        keywords = request.form['search_query'].lower().split(' ')
        return redirect(url_for('search_results', session_id=session_id, keywords=keywords, page=1))

    if _state.user_log_dir is not None:
        logging.getLogger(session_id).info(json.dumps(dict(
            page='index', url=request.url,
            goal=_state.user_sessions[session_id]['goal'],
        )))
    return map_action_to_html('start', session_id=session_id, instruction_text=instruction_text)


@app.route('/search_results/<session_id>/<keywords>/<page>', methods=['GET', 'POST'])
def search_results(session_id, keywords, page):
    instruction_text = _state.user_sessions[session_id]['goal']['instruction_text']
    page = convert_web_app_string_to_var('page', page)
    keywords = convert_web_app_string_to_var('keywords', keywords)
    top_n = get_top_n_product_from_keywords(
        keywords, _state.search_engine, _state.all_products,
        _state.product_item_dict, _state.attribute_to_asins,
    )
    products = get_product_per_page(top_n, page)
    html = map_action_to_html(
        'search', session_id=session_id, products=products,
        keywords=keywords, page=page, total=len(top_n),
        instruction_text=instruction_text,
    )
    logging.getLogger(session_id).info(json.dumps(dict(
        page='search_results', url=request.url,
        goal=_state.user_sessions[session_id]['goal'],
        content=dict(keywords=keywords, search_result_asins=[p['asin'] for p in products], page=page),
    )))
    return html


@app.route('/item_page/<session_id>/<asin>/<keywords>/<page>/<options>', methods=['GET', 'POST'])
def item_page(session_id, asin, keywords, page, options):
    options = literal_eval(options)
    product_info = _state.product_item_dict[asin]
    goal_instruction = _state.user_sessions[session_id]['goal']['instruction_text']
    product_info['goal_instruction'] = goal_instruction
    html = map_action_to_html(
        'click', session_id=session_id, product_info=product_info,
        keywords=keywords, page=page, asin=asin, options=options,
        instruction_text=goal_instruction, show_attrs=_state.show_attrs,
    )
    logging.getLogger(session_id).info(json.dumps(dict(
        page='item_page', url=request.url,
        goal=_state.user_sessions[session_id]['goal'],
        content=dict(keywords=keywords, page=page, asin=asin, options=options),
    )))
    return html


@app.route('/item_sub_page/<session_id>/<asin>/<keywords>/<page>/<sub_page>/<options>', methods=['GET', 'POST'])
def item_sub_page(session_id, asin, keywords, page, sub_page, options):
    options = literal_eval(options)
    product_info = _state.product_item_dict[asin]
    goal_instruction = _state.user_sessions[session_id]['goal']['instruction_text']
    product_info['goal_instruction'] = goal_instruction
    html = map_action_to_html(
        f'click[{sub_page}]', session_id=session_id, product_info=product_info,
        keywords=keywords, page=page, asin=asin, options=options,
        instruction_text=goal_instruction,
    )
    logging.getLogger(session_id).info(json.dumps(dict(
        page='item_sub_page', url=request.url,
        goal=_state.user_sessions[session_id]['goal'],
        content=dict(keywords=keywords, page=page, asin=asin, options=options),
    )))
    return html


@app.route('/done/<session_id>/<asin>/<options>', methods=['GET', 'POST'])
def done(session_id, asin, options):
    options = literal_eval(options)
    goal = _state.user_sessions[session_id]['goal']
    purchased_product = _state.product_item_dict[asin]
    price = _state.product_prices[asin]

    reward, reward_info = get_reward(purchased_product, goal, price=price, options=options, verbose=True)
    _state.user_sessions[session_id]['done'] = True
    _state.user_sessions[session_id]['reward'] = reward
    print(_state.user_sessions)

    logging.getLogger(session_id).info(json.dumps(dict(
        page='done', url=request.url, goal=goal,
        content=dict(asin=asin, options=options, price=price),
        reward=reward, reward_info=reward_info,
    )))
    del logging.root.manager.loggerDict[session_id]

    return map_action_to_html(
        f'click[{END_BUTTON}]',
        session_id=session_id, reward=reward, asin=asin, options=options,
        reward_info=reward_info, query=purchased_product['query'],
        category=purchased_product['category'],
        product_category=purchased_product['product_category'],
        goal_attrs=_state.user_sessions[session_id]['goal']['attributes'],
        purchased_attrs=purchased_product['Attributes'],
        goal=goal, mturk_code=generate_mturk_code(session_id),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='WebShop flask app backend configuration')
    parser.add_argument('--log', action='store_true', help='Log actions in trajectory file')
    parser.add_argument('--attrs', action='store_true', help='Show attributes tab in item page')
    args = parser.parse_args()

    if args.log:
        _state.user_log_dir = Path('user_session_logs/mturk')
        _state.user_log_dir.mkdir(parents=True, exist_ok=True)
    _state.show_attrs = args.attrs

    app.run(host='0.0.0.0', port=3000)
