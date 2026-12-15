"""Parse local evaluation questions with synthetic evidence."""

from inferagent.eval.questions import load_questions


def test_load_questions_for_local_corpus(tmp_path):
    answers = tmp_path / "answers.md"
    candidates = tmp_path / "candidates.md"
    answers.write_text(
        "### q01 港口为何关闭？\n"
        "- 必答：① 码头受损；② 等待巡检。\n"
        "- 关键段落：p7、p9–p11\n",
        encoding="utf-8",
    )
    candidates.write_text(
        "## 第 1 类\n| q01 | 易 | 港口为何关闭？ | [来源](https://example.com/q) |\n",
        encoding="utf-8",
    )

    question = load_questions(answers, candidates)["q01"]
    assert question.required == ["码头受损", "等待巡检。"]
    assert question.key_paragraphs == [(7, 7), (9, 11)]
    assert question.post == "https://example.com/q"
