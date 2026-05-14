# 工具调用实现详解

## WebShop 的"工具调用"是什么

WebShop 没有使用现代 LLM 的 function calling API，但它实现了一套**等价的工具调用机制**：

```
Agent 输出字符串动作  →  环境解析执行  →  返回新状态
"search[running shoes]"  →  调用 Lucene  →  返回搜索结果页文本
"click[Buy Now]"         →  调用奖励函数 →  返回奖励分数
```

这本质上就是工具调用：**动作 = 工具名 + 参数**。

---

## 动作解析器（工具路由）

**位置**：`web_agent_site/engine/engine.py`

```python
def parse_action(action: str) -> tuple[str, str | None]:
    """
    将动作字符串解析为 (工具名, 参数)
    
    'search[running shoes]'  → ('search', 'running shoes')
    'click[Buy Now]'         → ('click', 'Buy Now')
    'click[Description]'     → ('click', 'Description')
    'start'                  → ('start', None)
    """
    pattern = re.compile(r'(.+)\[(.+)\]')
    m = re.match(pattern, action)
    if m is None:
        return action, None
    return m.groups()  # (action_name, action_arg)
```

---

## 工具注册表（动作 → 执行逻辑）

```python
# 工具名到 HTML 模板的映射（相当于工具注册）
ACTION_TO_TEMPLATE = {
    'Description': 'description_page.html',   # 工具：查看商品描述
    'Features':    'features_page.html',       # 工具：查看商品特性
    'Reviews':     'review_page.html',         # 工具：查看评论
    'Attributes':  'attributes_page.html',     # 工具：查看属性
}

# 特殊工具常量
END_BUTTON    = 'Buy Now'        # 工具：购买
NEXT_PAGE     = 'Next >'         # 工具：翻页
PREV_PAGE     = '< Prev'         # 工具：上一页
BACK_TO_SEARCH = 'Back to Search' # 工具：返回搜索
```

---

## 工具执行流（完整链路）

```python
# WebAgentTextEnv.step() 中的工具调用链
def step(self, action: str):
    action_name, action_arg = parse_action(action)
    
    if action_name == 'search' and action_arg:
        # 工具：搜索
        # 内部调用：Lucene 搜索引擎
        status = self.browser.search(action_arg)
        
    elif action_name == 'click' and action_arg in self.text_to_clickable:
        # 工具：点击
        # 内部调用：Flask 路由 → 对应页面逻辑
        status = self.browser.click(action_arg, self.text_to_clickable)
        
    else:
        # 无效动作：不执行，reward=0
        status = {'reward': 0, 'done': False}
    
    return observation, reward, done, info
```

---

## 可用工具的动态发现

Agent 在每步可以查询当前可用的工具（动作）：

```python
def get_available_actions(self) -> dict:
    """
    动态发现当前页面可用的工具
    相当于 LLM function calling 中的 tools 列表
    """
    html_obj = self._parse_html()
    
    # 发现搜索工具
    search_bar = html_obj.find(id='search_input')
    has_search_bar = search_bar is not None
    
    # 发现点击工具（按钮 + 商品链接 + 选项）
    buttons = html_obj.find_all(class_='btn')
    product_links = html_obj.find_all(class_='product-link')
    buying_options = html_obj.select('input[type="radio"]')
    
    self.text_to_clickable = {
        b.get_text().lower(): b
        for b in buttons + product_links
    }
    for opt in buying_options:
        self.text_to_clickable[opt.get('value')] = opt
    
    return {
        'has_search_bar': has_search_bar,
        'clickables': list(self.text_to_clickable.keys()),
        # 示例输出：
        # ['next >', '< prev', 'back to search',
        #  'product title 1', 'product title 2',
        #  'description', 'features', 'reviews',
        #  'red', 'blue', 'size 10', 'buy now']
    }
```

---

## 与现代 LLM Function Calling 的对比

| 概念 | WebShop 实现 | OpenAI Function Calling |
|------|-------------|------------------------|
| 工具定义 | `ACTION_TO_TEMPLATE` 字典 | `tools` JSON schema |
| 工具调用格式 | `"click[Buy Now]"` | `{"name": "click", "arguments": {"target": "Buy Now"}}` |
| 工具路由 | `parse_action()` + if/elif | 框架自动路由 |
| 可用工具发现 | `get_available_actions()` | 静态 tools 列表 |
| 工具返回值 | HTML 文本 / 奖励分数 | JSON 结构化数据 |
| 错误处理 | 无效动作 → reward=0 | 抛出异常 |

---

## 用现代 LLM 替换 Agent 的实现方式

如果要用 GPT-4 / Claude 替换训练好的 BERT Agent：

```python
import openai

SYSTEM_PROMPT = """你是一个购物 Agent。
当前页面状态会以文本形式给出。
你必须输出以下格式之一的动作：
- search[关键词]     # 搜索商品
- click[按钮文本]    # 点击按钮或商品
可用的点击目标会在状态中列出。"""

def llm_agent(obs: str, info: dict) -> str:
    valid_acts = info['valid']
    user_msg = f"""
购物指令：{info['goal']}

当前页面：
{obs}

可用动作：
{chr(10).join(valid_acts)}

请输出一个动作："""
    
    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg}
        ]
    )
    return response.choices[0].message.content.strip()

# 使用
env = gym.make('WebAgentTextEnv-v0', observation_mode='text')
obs, info = env.reset()
for _ in range(100):
    action = llm_agent(obs, info)
    obs, reward, done, info = env.step(action)
    if done:
        print(f"最终奖励: {reward:.2f}")
        break
```

---

## 工具调用的搜索特殊前缀（隐藏工具）

搜索工具支持 4 种特殊模式，相当于 4 个不同的工具：

```python
# 这些是 Agent 可以学会使用的"高级工具"
search[<r>]              # 工具：随机浏览（探索用）
search[<a> waterproof]   # 工具：按属性精确过滤
search[<c> Electronics]  # 工具：按类别浏览
search[<q> running shoes]# 工具：按原始查询词匹配
search[running shoes men]# 工具：普通 Lucene 全文搜索
```

训练好的 BART 模型会学会生成这些特殊前缀，相当于学会了**工具选择**。
