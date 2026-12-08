# 24 周自学计划：吴翼深度学习 × COS 511 × 科学空间

网站：https://bj1307.github.io/dl-study-plan/

- 主线：清华吴翼《深度学习》2025 第 7–10 讲，配合 CS336、ARENA、Tri Dao COS 597A、CME 295、Chi Jin 强化学习。
- COS 511：Hazan 理论机器学习，按 2026 年 19 讲视频嵌入。
- 科学空间（kexue.fm）：461 篇文章排进 24 周，附导读；页面上的勾选框会把阅读进度保存在浏览器里。

## 修改内容

内容源文件在 `src/`：

- `intro.md`、`materials.md`、`standards.md`：概览、材料总表、"学会"的标准
- `weeks_a.md` … `weeks_e.md`：第 0–23 周，每周以 `=== 周次 | 标题 | 日期 | 时间` 开头
- `:::kx … :::` 块是科学空间导读，一行一篇：`★ 编号 | 讲什么 | 盯住 | 对应`，或 `☆/数/生/N/优 编号[,编号…] | 导读`
- `data/assign.txt`：每篇文章所在的周和层级，构建时会和页面逐篇核对

改完后重新生成：

```
pip install markdown-it-py
python3 src/build.py
```

科学空间文章版权归原作者苏剑林所有，本站只提供链接和阅读导读。
