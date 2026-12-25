"""Self-written sample material for demonstrating the review workflow."""

SAMPLE_FRAMEWORK = {
    "title": "空间解析几何与立体几何（示例章节）",
    "chapters": [
        {
            "title": "第 1 章 空间曲面",
            "summary": "平面、球面以及两类常见二次曲面。",
            "sections": [
                {
                    "title": "1.1 平面与球面",
                    "knowledge_points": [
                        {
                            "name": "平面方程",
                            "description": "由点法式或一般式识别平面，并求法向量、交点与距离。",
                        },
                        {
                            "name": "球面方程",
                            "description": "把一般方程配方成标准形式，读出球心和半径。",
                        },
                    ],
                },
                {
                    "title": "1.2 常见曲面",
                    "knowledge_points": [
                        {
                            "name": "旋转曲面",
                            "description": "识别由平面曲线绕坐标轴旋转得到的曲面，如旋转抛物面。",
                        },
                        {
                            "name": "柱面",
                            "description": "母线平行于某个坐标轴的柱面方程与形状。",
                        },
                    ],
                },
            ],
        },
        {
            "title": "第 2 章 正方体的截面",
            "summary": "正方体被平面所截的形状与面积。",
            "sections": [
                {
                    "title": "2.1 截面的形状与度量",
                    "knowledge_points": [
                        {
                            "name": "正方体截面",
                            "description": "平面与正方体各面相交形成的多边形（三角形到六边形）。",
                        },
                        {
                            "name": "截面面积",
                            "description": "求特殊截面（如正六边形）的边长与面积。",
                        },
                    ],
                }
            ],
        },
    ],
}

SAMPLE_EXAM = {
    "title": "空间解析几何阶段测验（示例）",
    "questions": [
        {
            "number": 1,
            "stem": "球面 x^2 + y^2 + z^2 = 4 的半径是多少？",
            "options": [],
            "answer": "2",
            "explanation": "这是标准形式 x^2 + y^2 + z^2 = R^2，所以 R = 2。",
            "knowledge_point": "球面方程",
        },
        {
            "number": 2,
            "stem": "方程 x^2 + y^2 + z^2 - 2x + 4y = 0 表示的球面半径是多少？",
            "options": [],
            "answer": "√5",
            "explanation": "配方得 (x - 1)^2 + (y + 2)^2 + z^2 = 5，因此半径是 √5。",
            "knowledge_point": "球面方程",
        },
        {
            "number": 3,
            "stem": "平面 2x - y + z = 3 的一个法向量是什么？",
            "options": [],
            "answer": "(2, -1, 1)",
            "explanation": "平面一般式 Ax + By + Cz = D 的法向量可以取 (A, B, C)。",
            "knowledge_point": "平面方程",
        },
        {
            "number": 4,
            "stem": "平面 x + 2y - z = 4 与 z 轴的交点坐标是什么？",
            "options": [],
            "answer": "(0, 0, -4)",
            "explanation": "z 轴上 x = y = 0，代入得 -z = 4，所以 z = -4。",
            "knowledge_point": "平面方程",
        },
        {
            "number": 5,
            "stem": "方程 z = x^2 + y^2 在三维空间中表示什么曲面？",
            "options": [],
            "answer": "旋转抛物面",
            "explanation": "把抛物线 z = x^2 绕 z 轴旋转，得到 z = x^2 + y^2，是开口向上的旋转抛物面。",
            "knowledge_point": "旋转曲面",
        },
        {
            "number": 6,
            "stem": "方程 x^2 + y^2 = 1 在三维空间中表示什么曲面？",
            "options": [],
            "answer": "圆柱面（母线平行于 z 轴）",
            "explanation": "方程不含 z，说明沿 z 轴方向形状不变；它是半径为 1、母线平行于 z 轴的圆柱面。",
            "knowledge_point": "柱面",
        },
        {
            "number": 7,
            "stem": "棱长为 2 的正方体被平面 x + y + z = 0 截得的截面是什么形状？",
            "options": [],
            "answer": "正六边形",
            "explanation": "平面经过正方体六条棱的中点，六条边相等、六个角相等，因此截面是正六边形。",
            "knowledge_point": "正方体截面",
        },
        {
            "number": 8,
            "stem": "上题中正六边形截面的面积是多少？（正方体棱长为 2）",
            "options": [],
            "answer": "3√3",
            "explanation": "正六边形边长为 √2，面积为 (3√3 / 2) × (√2)^2 = 3√3。",
            "knowledge_point": "截面面积",
        },
    ],
}

SAMPLE_WRONG_NUMBERS = "2, 5, 6, 8"

SAMPLE_PRACTICE: dict[str, list[dict]] = {
    "平面方程": [
        {
            "stem": "平面 3x - 2y + z = 6 的一个法向量是？",
            "options": ["(3, -2, 1)", "(3, 2, 1)", "(-2, 1, 6)", "(1, 1, 1)"],
            "answer_index": 0,
            "explanation": "一般式 Ax + By + Cz = D 的法向量可以取 (A, B, C)。",
        },
        {
            "stem": "平面 x - y + 2z = 4 与 x 轴的交点坐标是？",
            "options": ["(4, 0, 0)", "(0, -4, 0)", "(0, 0, 2)", "(4, 4, 4)"],
            "answer_index": 0,
            "explanation": "x 轴上 y = z = 0，代入得 x = 4。",
        },
    ],
    "球面方程": [
        {
            "stem": "球面 (x - 1)^2 + (y + 1)^2 + z^2 = 9 的球心和半径是？",
            "options": [
                "球心 (1, -1, 0)，半径 3",
                "球心 (1, 1, 0)，半径 3",
                "球心 (-1, 1, 0)，半径 9",
                "球心 (1, -1, 0)，半径 √3",
            ],
            "answer_index": 0,
            "explanation": "标准形式 (x-a)^2 + (y-b)^2 + (z-c)^2 = R^2，球心 (1, -1, 0)，R = 3。",
        },
        {
            "stem": "方程 x^2 + y^2 + z^2 + 2x - 4y = 0 表示的球面半径是？",
            "options": ["√5", "5", "√3", "2"],
            "answer_index": 0,
            "explanation": "配方得 (x + 1)^2 + (y - 2)^2 + z^2 = 5，因此 R = √5。",
        },
    ],
    "旋转曲面": [
        {
            "stem": "下列曲面中，可以由平面曲线绕 z 轴旋转得到的是？",
            "options": ["z = x^2 + y^2", "z = x^2 - y^2", "z = xy", "x + y + z = 1"],
            "answer_index": 0,
            "explanation": "z = x^2 + y^2 只依赖到 z 轴的距离，旋转对称；z = x^2 - y^2 和 z = xy 在绕 z 轴旋转后不会保持不变。",
        },
        {
            "stem": "方程 z = x^2 + y^2 表示的曲面是？",
            "options": ["旋转抛物面", "双曲抛物面", "圆锥面", "圆柱面"],
            "answer_index": 0,
            "explanation": "它由抛物线 z = x^2 绕 z 轴旋转得到，是开口向上的旋转抛物面。",
        },
    ],
    "柱面": [
        {
            "stem": "方程 x^2 + y^2 = 4 在三维空间中表示什么曲面？",
            "options": ["母线平行于 z 轴的圆柱面", "球面", "旋转抛物面", "平面"],
            "answer_index": 0,
            "explanation": "方程不含 z，沿 z 轴平移不变，是半径 2、母线平行于 z 轴的圆柱面。",
        },
        {
            "stem": "方程 y^2 = 2x 在三维空间中表示什么曲面？",
            "options": ["母线平行于 z 轴的抛物柱面", "母线平行于 x 轴的圆柱面", "圆锥面", "平面"],
            "answer_index": 0,
            "explanation": "方程不含 z，因此沿 z 轴平移不变，是母线平行于 z 轴的抛物柱面。",
        },
    ],
    "正方体截面": [
        {
            "stem": "用平面截正方体，截面边数不可能是？",
            "options": ["3", "4", "5", "7"],
            "answer_index": 3,
            "explanation": "正方体只有 6 个面，截面最多有 6 条边，因此不可能是七边形。",
        },
        {
            "stem": "用经过六条棱中点的平面截正方体，截面是？",
            "options": ["正三角形", "正方形", "正五边形", "正六边形"],
            "answer_index": 3,
            "explanation": "平面与六个面各交于一条边，截面是六条边都相等的正六边形。",
        },
    ],
    "截面面积": [
        {
            "stem": "棱长为 2 的正方体，平面 x + y + z = 0 截得的正六边形边长是？",
            "options": ["√2", "2", "√3", "2√2"],
            "answer_index": 0,
            "explanation": "相邻两个截面顶点是两条相邻棱的中点，例如 (1, -1, 0) 和 (1, 0, -1)，距离为 √2。",
        },
        {
            "stem": "棱长为 2 的正方体，平面 x + y + z = 0 截得的正六边形面积是？",
            "options": ["3√3", "2√3", "6", "3"],
            "answer_index": 0,
            "explanation": "正六边形面积 = (3√3 / 2) × 边长^2 = (3√3 / 2) × 2 = 3√3。",
        },
    ],
}
