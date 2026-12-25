# 🧊 空间截面 · 立体几何复习器

一个用 **Python + Streamlit** 做的 AI 辅助立体几何复习项目：在 3D 正方体上拖动切割平面，观察三角形、四边形、五边形和六边形的截面；先猜后看，记录作答，并在需要时让 AI 用文字讲一讲。

项目重点不是“动画好看”，而是三个环节的闭环：

**先自己判断 → 动手转动验证 → 记录并回看易错形状**

> 几何结果由 Python + NumPy 精确计算；AI 只负责讲解，不参与决定截面形状。

## ✨ 功能

- **3D 截面探究**：可旋转的正方体、半透明切割平面、实时计算并高亮截面。
- **连续调整平面**：法向量倾角 θ、方位角 φ、相对位置 t 均可连续调节。
- **典型截面预设**：正六边形、等边三角形、正方形、矩形、五边形、小三角形。
- **猜一猜模式**：先隐藏截面，判断“截面是几边形”，提交后显示答案并计分。
- **学习记录**：用 SQLite 保存匿名作答，Pandas 统计、Plotly 展示各形状正确率。
- **AI 讲解（可选）**：配置 `LLM_API_KEY` 后由大模型生成讲解；没有 Key 自动回退到本地规则讲解。
- **可测试**：核心几何、数据库、AI 回退和绘图均有 pytest 测试。

## 🚀 快速开始

环境：Python 3.13（已在 Windows 上测试）。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

如果 PowerShell 不允许激活虚拟环境，可以直接运行：

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

启动后在浏览器打开终端里显示的本地地址（通常是 `http://localhost:8501`）。

项目配置已经关闭 Streamlit 的首次邮箱询问和用量统计，启动时不会再要求输入邮箱。

## 🎮 使用说明

### 探究截面

右侧选择典型截面，或拖动三个滑块调整平面。左侧 3D 图可以拖动旋转、滚轮缩放。

- 橙色：切割平面
- 红色：截面
- 蓝色：正方体

不想先看答案时，取消勾选 **显示截面与答案**。调整好后点击 **讲一讲**（配置 Key 后显示为“AI 讲一讲”）。

### 猜一猜

点击“开始练习”，系统随机展示一个不含截面的平面。先选择“三角形 / 四边形 / 五边形 / 六边形”，提交后查看答案，并可让 AI 讲一讲。

### 学习记录

查看总题数、正确率、各截面类型正确率和最近作答。

> 记录默认保存在本机 `data/progress.db`，该文件已在 `.gitignore` 中忽略，不会被提交到 GitHub。

## 🔑 AI 讲解配置（可选）

核心功能不需要 API Key。配置后，“讲一讲”会调用 DeepSeek/OpenAI 兼容的聊天接口；调用失败或未配置时自动使用本地讲解。

1. 复制配置模板：

   ```powershell
   Copy-Item .env.example .env
   ```

2. 在 DeepSeek 开放平台（或其它 OpenAI 兼容服务）创建自己的 API Key，填入 `.env`：

   ```dotenv
   LLM_API_KEY=sk-你的密钥
   LLM_BASE_URL=https://api.deepseek.com
   LLM_MODEL=deepseek-chat
   ```

3. 重新启动应用。

注意事项：

- **不要把 `.env` 提交到 GitHub**，也不要发到群聊或截图里。
- 如果使用 OpenAI 或其它服务，修改 `LLM_BASE_URL` 和 `LLM_MODEL` 即可。
- 部署到 Streamlit Community Cloud 时，在平台的 Secrets / 环境变量中设置 `LLM_API_KEY`，不要把 Key 写进代码或仓库。
- AI 讲解可能出现事实性错误，界面上会标注“由 AI 生成，仅供理解参考”；几何结论以程序计算为准。

## 🧠 核心算法

1. 正方体取中心在原点、棱长为 2，顶点坐标为 \((\pm 1, \pm 1, \pm 1)\)。
2. 平面表示为 \(n \cdot x = d\)，其中法向量 \(n\) 由 \((\theta, \phi)\) 生成，偏移量由相对位置 \(t\) 控制。
3. 对正方体的 12 条棱逐一求与平面的交点，并处理“平面经过顶点/棱”的退化情况。
4. 将交点投影到平面上，用二维凸包去掉重复或共线点，按顺序恢复 3D 多边形。
5. 通过边数与边/角关系判断形状，例如正方形、矩形、等边三角形、正六边形；用鞋带公式计算面积。
6. 3D 渲染使用 Plotly；知识/概念的可视化本身不依赖大模型。

算法实现在 [`core/geometry.py`](core/geometry.py)，测试见 [`tests/test_geometry.py`](tests/test_geometry.py)。

## 🗂️ 项目结构

```text
solid-geometry-review/
├── app.py                # Streamlit 页面
├── core/
│   ├── geometry.py       # 平面与正方体求交、凸包、形状分类
│   ├── presets.py        # 典型截面预设
│   ├── storage.py        # SQLite 作答记录
│   ├── tutor.py          # AI 讲解 + 本地回退
│   └── visualize.py      # Plotly 3D 图
├── tests/                # pytest 测试
├── data/                 # 本地数据库（运行时生成，已忽略）
├── assets/               # 可放运行截图
├── .streamlit/config.toml
├── requirements.txt
├── pytest.ini
├── .env.example
└── .gitignore
```

## ✅ 测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```

当前测试覆盖 6 个预设截面、退化情况、面积、数据库读写、AI 无 Key 回退和 Plotly 图层数量。

## ⚠️ 已知限制

- 当前只支持**正方体**的平面截面，不支持任意多面体、圆锥曲线等。
- 当前版本没有书本/试卷文件导入、OCR、错题集和强化练习生成——这些是下一阶段要做的功能。
- 学习记录是单机 SQLite，没有账号系统和多用户隔离。
- 当前没有移动端专门适配；建议在桌面浏览器中使用。
- AI 讲解只做解释，不做几何判断；大模型仍可能出错。

## 🗺️ 后续路线

这个项目希望发展成完整的学习闭环：

- [ ] 导入教材章节（文字型 PDF）→ 生成章节知识框架
- [ ] 导入作业/试卷 → 结构化题目、生成错题集
- [ ] 错题详解带教材页码引用
- [ ] 按薄弱知识点生成强化练习（AI 生成题待审核）
- [ ] 间隔重复与复习计划
- [ ] 多用户和在线部署

## 🚀 可选：部署成在线演示

1. 把本项目推送到公开的 GitHub 仓库。
2. 在 [Streamlit Community Cloud](https://share.streamlit.io/) 新建应用，选择该仓库和 `app.py`。
3. 在应用设置里添加 `LLM_API_KEY`（可选）。
4. 把生成的 `*.streamlit.app` 链接贴到 GitHub README 顶部。

GitHub 仓库链接用于查看/下载代码；在线演示链接用于直接打开使用，两者不是一回事。
