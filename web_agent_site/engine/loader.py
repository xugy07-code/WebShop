"""
Product loading and preprocessing.

Extracted from engine.py to keep engine.py focused on search/routing logic.
"""
import json
import random
import re
from collections import defaultdict
from decimal import Decimal

from tqdm import tqdm
from rich import print

from web_agent_site.utils import (
    DEFAULT_ATTR_PATH,
    HUMAN_ATTR_PATH,
)


def clean_product_keys(products):
    """Remove unused raw fields from each product dict."""
    _drop = {
        'product_information', 'brand', 'brand_url', 'list_price',
        'availability_quantity', 'availability_status', 'total_reviews',
        'total_answered_questions', 'seller_id', 'seller_name',
        'fulfilled_by_amazon', 'fast_track_message', 'aplus_present',
        'small_description_old',
    }
    for product in products:
        for key in _drop:
            product.pop(key, None)
    print('Keys cleaned.')
    return products


def generate_product_prices(all_products):
    """Assign a single float price to each product (random if range given)."""
    product_prices = {}
    for product in all_products:
        asin = product['asin']
        pricing = product['pricing']
        if not pricing:
            price = 100.0
        elif len(pricing) == 1:
            price = pricing[0]
        else:
            price = random.uniform(*pricing[:2])
        product_prices[asin] = price
    return product_prices


def load_products(filepath, num_products=None, human_goals=True):
    """
    Load and normalise products from *filepath*.

    Returns:
        all_products       – list of cleaned product dicts
        product_item_dict  – {asin: product}
        product_prices     – {asin: float}
        attribute_to_asins – {attribute: set(asins)}
    """
    with open(filepath) as f:
        products = json.load(f)
    print('Products loaded.')
    products = clean_product_keys(products)

    # Reviews disabled (file not always present); keep stubs for compatibility.
    all_reviews: dict = {}
    all_ratings: dict = {}

    with open(DEFAULT_ATTR_PATH) as f:
        attributes = json.load(f)
    with open(HUMAN_ATTR_PATH) as f:
        human_attributes = json.load(f)
    print('Attributes loaded.')

    if num_products is not None:
        products = products[:num_products]

    seen_asins: set = set()
    all_products = []
    attribute_to_asins: dict = defaultdict(set)

    for i, p in tqdm(enumerate(products), total=len(products)):
        asin = p['asin']
        if asin == 'nan' or len(asin) > 10 or asin in seen_asins:
            continue
        seen_asins.add(asin)

        # Core fields
        products[i]['Title'] = p['name']
        products[i]['Description'] = p['full_description']
        products[i]['Reviews'] = all_reviews.get(asin, [])
        products[i]['Rating'] = all_ratings.get(asin, 'N.A.')

        # Normalise review schema
        for r in products[i]['Reviews']:
            if 'score' not in r:
                r['score'] = r.pop('stars')
            r.setdefault('body', r.pop('review', ''))

        products[i]['BulletPoints'] = (
            p['small_description']
            if isinstance(p['small_description'], list)
            else [p['small_description']]
        )

        # Price
        pricing = p.get('pricing')
        if not pricing:
            pricing = [100.0]
            price_tag = '$100.0'
        else:
            pricing = [
                float(Decimal(re.sub(r'[^\d.]', '', price)))
                for price in pricing.split('$')[1:]
            ]
            if len(pricing) == 1:
                price_tag = f'${pricing[0]}'
            else:
                price_tag = f'${pricing[0]} to ${pricing[1]}'
                pricing = pricing[:2]
        products[i]['pricing'] = pricing
        products[i]['Price'] = price_tag

        # Options / images
        options: dict = {}
        option_to_image: dict = {}
        for option_name, option_contents in (p['customization_options'] or {}).items():
            if option_contents is None:
                continue
            option_name = option_name.lower()
            option_values = []
            for oc in option_contents:
                val = oc['value'].strip().replace('/', ' | ').lower()
                option_values.append(val)
                option_to_image[val] = oc.get('image')
            options[option_name] = option_values
        products[i]['options'] = options
        products[i]['option_to_image'] = option_to_image

        # Attributes
        if asin in attributes and 'attributes' in attributes[asin]:
            products[i]['Attributes'] = attributes[asin]['attributes']
        else:
            products[i]['Attributes'] = ['DUMMY_ATTR']

        if human_goals:
            if asin in human_attributes:
                products[i]['instructions'] = human_attributes[asin]
        else:
            products[i]['instruction_text'] = attributes[asin].get('instruction')
            products[i]['instruction_attributes'] = attributes[asin].get('instruction_attributes')

        products[i]['MainImage'] = p['images'][0]
        products[i]['query'] = p['query'].lower().strip()

        all_products.append(products[i])

    for p in all_products:
        for a in p['Attributes']:
            attribute_to_asins[a].add(p['asin'])

    product_item_dict = {p['asin']: p for p in all_products}
    product_prices = generate_product_prices(all_products)
    return all_products, product_item_dict, product_prices, attribute_to_asins
