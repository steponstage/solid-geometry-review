from core.textbook import TextbookChunk, chunk_textbook, find_evidence, split_pages


def test_split_pages_reads_markers_and_plain_text():
    text = "[第 1 页]\n第一页内容\n\n[第 3 页]\n第三页内容"
    assert split_pages(text) == [(1, "第一页内容"), (3, "第三页内容")]
    assert split_pages("没有页码标记的文本") == [(None, "没有页码标记的文本")]


def test_chunk_textbook_splits_long_pages_and_keeps_page():
    sentence = "球面方程与半径的讲解。" * 40
    chunks = chunk_textbook("[第 2 页]\n" + sentence, chunk_chars=120, overlap=20)
    assert len(chunks) > 1
    assert {chunk.page for chunk in chunks} == {2}
    assert all(chunk.text for chunk in chunks)


def test_find_evidence_returns_relevant_page():
    text = """[第 1 页]
球面方程 (x-a)^2+(y-b)^2+(z-c)^2=R^2，球心为 (a,b,c)，半径为 R。
配方后可求出球心和半径。

[第 2 页]
柱面方程 x^2+y^2=1 表示母线平行于 z 轴的圆柱面。

[第 3 页]
正方体被平面 x+y+z=0 截得的截面是正六边形。
正六边形面积是边长的平方乘以 3√3/2。
"""
    chunks = chunk_textbook(text)
    sphere = find_evidence(
        "方程 x^2+y^2+z^2-2x+4y=0 表示的球面半径是多少？", chunks
    )
    assert sphere and sphere[0].page == 1
    hexagon = find_evidence("正方体截面是正六边形，面积怎么求？", chunks)
    assert hexagon and hexagon[0].page == 3
    assert find_evidence("完全无关的词", chunks) == []
    assert find_evidence("球面", []) == []
    assert isinstance(chunks[0], TextbookChunk)
