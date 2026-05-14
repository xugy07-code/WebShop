#!/bin/bash
# docs.sh — 用 docsify 预览 docs-cn 中文文档
# 用法：./docs.sh [port]
# 默认端口：3001（避免与 WebShop 的 3000 冲突）

set -e

PORT=${1:-3001}
DOCS_DIR="$(cd "$(dirname "$0")/docs-cn" && pwd)"

echo "📚 WebShop 中文文档"
echo "   文档目录：$DOCS_DIR"
echo "   访问地址：http://localhost:$PORT"
echo ""
echo "   目录结构："
echo "   ├── architecture/  系统架构"
echo "   ├── flow/          交互流程 & 奖励机制"
echo "   ├── tech/          技术栈 & 搜索引擎"
echo "   ├── core-code/     核心代码解析"
echo "   ├── training/      训练体系 & 工具调用"
echo "   ├── refactor/      简化分析 & 重构方案"
echo "   └── integration/   Target 平台整合"
echo ""

# 检查 docsify-cli 是否安装
if ! command -v docsify &> /dev/null; then
  echo "⚠️  未找到 docsify-cli，正在安装..."
  if command -v npm &> /dev/null; then
    npm install -g docsify-cli
  else
    echo "❌ 需要先安装 Node.js / npm"
    echo "   macOS: brew install node"
    echo "   或访问 https://nodejs.org"
    exit 1
  fi
fi

echo "🚀 启动 docsify 服务器..."
docsify serve "$DOCS_DIR" --port "$PORT" --open
