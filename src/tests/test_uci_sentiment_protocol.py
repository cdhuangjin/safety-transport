import pytest

from run_021_uci_sentiment_text_protocol import fixed_metrics, read_labelled_sentences


def test_read_labelled_sentences_parses_tab_delimited_labels(tmp_path):
    path = tmp_path / "sentences.txt"
    path.write_text("good service\t1\nbad service\t0\n", encoding="utf-8")
    texts, labels = read_labelled_sentences(path)
    assert texts == ["good service", "bad service"]
    assert labels == [1, 0]


def test_read_labelled_sentences_preserves_unicode_nel_inside_a_sentence(tmp_path):
    path = tmp_path / "sentences.txt"
    path.write_text("the script is\u0085was there a script?\t0\n", encoding="utf-8")
    texts, labels = read_labelled_sentences(path)
    assert texts == ["the script is\u0085was there a script?"]
    assert labels == [0]


def test_fixed_metrics_uses_provided_proxy_edges_for_all_methods():
    probabilities = [[0.9, 0.1], [0.4, 0.6], [0.3, 0.7]]
    labels = [0, 1, 0]
    result = fixed_metrics(probabilities, labels, [[0], [1], [1]], [0.1, 0.5, 0.9], [0.0, 0.4, 1.0])
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["mean_set_size"] == pytest.approx(1.0)
    assert [item["count"] for item in result["risk_bin_metrics"]] == [1, 2]
    assert result["risk_bin_metrics"][0]["coverage"] == pytest.approx(1.0)
    assert result["risk_bin_metrics"][1]["coverage"] == pytest.approx(0.5)
