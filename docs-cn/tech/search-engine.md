# 搜索引擎详解

## 架构

```
商品 JSON 数据
      │
      ▼
convert_product_file_format.py
      │  将 items.json 转换为 Lucene 文档格式
      │  每个文档包含：id(asin), title, description, bullets
      ▼
run_indexing.sh
      │  调用 pyserini 构建倒排索引
      ▼
search_engine/indexes/   ← Lucene 索引文件
      │
      ▼
LuceneSearcher (pyserini)
      │  init_search_engine() 加载
      │  search(keywords, k=50) 返回 top-50
      ▼
get_top_n_product_from_keywords()
      │  解析特殊前缀 or 调用 Lucene
      ▼
get_product_per_page()
      │  每页 10 个
      ▼
搜索结果页
```

## 特殊搜索前缀

这是 WebShop 的一个重要设计，允许 Agent 用特殊指令绕过文本搜索：

| 前缀 | 示例 | 行为 |
|------|------|------|
| `<r>` | `<r>` | 随机返回 50 个商品 |
| `<a>` | `<a> waterproof` | 返回有 "waterproof" 属性的所有商品 |
| `<c>` | `<c> Electronics` | 返回 Electronics 类别的所有商品 |
| `<q>` | `<q> running shoes` | 返回原始查询词为 "running shoes" 的商品 |

## 索引重建

```bash
cd search_engine
python convert_product_file_format.py  # 必须先运行
./run_indexing.sh                       # 构建索引
```

> **注意**：更换数据集后必须重建索引，否则搜索结果为空。

## BM25 备用

`rank_bm25` 包也在依赖中，但当前主要用 Lucene。BM25 可作为无 Java 环境时的备用方案。
