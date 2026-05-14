# 核心代码解析：Gym 环境

## WebAgentTextEnv 工作原理

**位置**：`web_agent_site/envs/web_agent_text_env.py`

### 内部架构

```
WebAgentTextEnv
    │
    ├── SimServer（内嵌 Flask 应用，不启动真实 HTTP 服务）
    │       └── 直接调用 Flask test_client()
    │
    └── SimBrowser（模拟浏览器行为）
            ├── search(keywords) → POST 到 /search_results/...
            └── click(element)   → GET 到对应 URL
```

### 标准 Gym 接口

```python
import gym
from web_agent_site.envs import WebAgentTextEnv

env = gym.make('WebAgentTextEnv-v0',
    observation_mode='text',   # 'text' 或 'html'
    num_products=1000,         # 加载商品数量
    human_goals=True,          # 使用人工指令
    get_image=False,           # 是否加载图像特征
    num_prev_obs=0,            # 历史观察数量
    num_prev_actions=0,        # 历史动作数量
)

obs, info = env.reset()
# obs 格式（text 模式）：
# "Amazon Shopping Game [SEP] Instruction: [SEP] Find me slim fit jeans..."

action = 'search[slim fit jeans]'
obs, reward, done, info = env.step(action)
# reward: 0.0（未购买时）
# done: False（未购买时）

# 购买后：
action = 'click[Buy Now]'
obs, reward, done, info = env.step(action)
# reward: 0.0 ~ 1.0
# done: True
```

### 观察格式

```python
# text 模式的观察（用 [SEP] 分隔各部分）：
"Amazon Shopping Game [SEP] Instruction: [SEP] {指令} [SEP] {当前页面文本}"

# 如果启用历史：
"{当前观察} [SEP] {上一个动作} [SEP] {上一个观察} ..."
```

### 可用动作查询

```python
available = env.get_available_actions()
# 返回：
{
    'has_search_bar': True,
    'clickables': ['search', 'product title 1', 'product title 2', ...]
}
```

## 关键设计：SimServer vs 真实 HTTP

```python
# SimServer 直接使用 Flask test_client，不走网络
# 这使得 TextEnv 可以在没有运行 Flask 服务器的情况下独立使用
self.server = SimServer(base_url, file_path, ...)
self.browser = SimBrowser(self.server)
```

这是 TextEnv 比 SiteEnv 快得多的原因——无网络开销，无浏览器渲染。

## WebAgentSiteEnv

需要：
1. 运行 `./run_dev.sh` 启动 Flask 服务器
2. 将 `chromedriver` 放在 `web_agent_site/envs/chromedriver`
3. ChromeDriver 版本必须与本机 Chrome 版本匹配

```python
env = gym.make('WebAgentSiteEnv-v0')
# 使用 Selenium 控制真实 Chrome 浏览器
# observation 是完整 HTML 字符串
```
