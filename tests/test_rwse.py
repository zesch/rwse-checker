import pytest
from rwse_checker import MASK, RWSE_Checker

CONFUSION_SETS = [['their','there'],['to','too','two']]


@pytest.fixture(scope="module")
def bert():
    return RWSE_Checker(confusion_sets=CONFUSION_SETS, model_name="bert-base-uncased")


@pytest.fixture(scope="module")
def roberta():
    return RWSE_Checker(
        confusion_sets=CONFUSION_SETS + [['advise','advice'],['breath','breadth']],
        model_name="roberta-base"
    )


def words(results):
    return [result["token_str"] for result in results]


def test_str(bert):
    assert str(bert) == "RWSE_Checker(model='bert-base-uncased', gpu=-1, mask_token='[MASK]', confusion_set_keys=['their', 'there', 'to', 'too', 'two'])"


def test_check(bert):
    results = bert.check("there", "I want to buy __MASK__ cars.")
    assert words(results) == ["their", "there"]
    assert results[0]["score"] == pytest.approx(0.0019388, rel=0.001)
    assert results[0]["sequence"] == "i want to buy their cars."


def test_check_token_not_in_confusion_sets(bert):
    assert bert.check("house", "I want to buy a __MASK__.") == []
    assert bert.correct("House", "I want to buy a __MASK__.") == ("house", 0.0, False)


def test_correct(bert):
    correction, certainty, _ = bert.correct("there", "I want to buy __MASK__ cars.")
    assert correction == "their"
    assert certainty == pytest.approx(2.1128, 0.001)

    correction, certainty, _ = bert.correct("too", "I want __MASK__ buy their cars.")
    assert correction == "to"
    assert certainty == pytest.approx(5.3800, 0.001)


def test_correct_magnitude(bert):
    assert bert.correct("there", "I want to buy __MASK__ cars.", magnitude=1000) == ("there", 0.0, False)


def test_correct_when_token_also_occurs_elsewhere(bert):
    correction, _, _ = bert.correct("there", "I know there are people who sold __MASK__ cars.")
    assert correction == "their"


def test_mask_next_to_punctuation(bert):
    assert words(bert.check("their", "I went __MASK__."))[0] == "there"


def test_mask_must_occur_exactly_once(bert):
    with pytest.raises(ValueError, match=MASK):
        bert.check("there", "I want to buy cars.")
    with pytest.raises(ValueError, match=MASK):
        bert.check("there", "__MASK__ want to buy __MASK__ cars.")


def test_check_sentence(bert):
    results = bert.check_sentence(['There', 'cars', 'go', 'to', 'the', 'shop', 'too', 'sell', 'to', 'people'])
    assert [set(words(result)) for result in results] == [{"their", "there"}] + 3 * [{"to", "too", "two"}]
    assert [words(result)[0] for result in results] == ["their", "to", "to", "to"]
    # batching does not change scores
    single = bert.check("too", "There cars go to the shop __MASK__ sell to people")
    assert [r["score"] for r in results[2]] == pytest.approx([r["score"] for r in single], rel=1e-3)


def test_check_sentence_without_candidates(bert):
    assert bert.check_sentence(['Nice', 'cars']) == []
    assert bert.check_sentence([]) == []


def test_check_sentence_case_sensitive():
    checker = RWSE_Checker("bert-base-cased", [['Their','There'],['their','there']], case_sensitive=True)
    results = checker.check_sentence(['There', 'cars', 'are', 'over', 'there'])
    assert [set(words(result)) for result in results] == [{"Their", "There"}, {"their", "there"}]
    assert words(results[0])[0] == "Their"


def test_words_are_scored_with_preceding_space(roberta):
    results = roberta.check("there", "I want to buy __MASK__ cars.")
    assert words(results) == ["their", "there"]
    # scoring "their" without the space only gives 3e-7
    assert results[0]["score"] > 1e-4
    assert not results[0]["oov_fallback"]


def test_correct_returns_whole_words(roberta):
    assert roberta.correct("advise", "She gave me some good __MASK__ yesterday.")[::2] == ("advice", False)

    # "borrows" is not in the vocabulary and scored by its first subword "borrow"
    checker = RWSE_Checker("bert-base-uncased", [["burrows", "borrows"]])
    assert set(words(checker.check("borrows", "He __MASK__ money."))) == {"burrows", "borrows"}
    assert checker.correct("burrows", "He likes to __MASK__ money from the bank.")[::2] == ("borrows", True)


@pytest.mark.parametrize("model", ["bert-base-uncased", "roberta-base", "distilbert-base-uncased"])
def test_models(model):
    checker = RWSE_Checker(confusion_sets=CONFUSION_SETS, model_name=model)
    assert checker.correct("there", "I want to buy __MASK__ cars.")[0] == "their"


def test_load_confusion_sets(bert, tmp_path):
    path = tmp_path / "sets.csv"
    path.write_text("Three,Tree,three,tree\n\ntheir, there\nthere,they\n", encoding="utf-8")
    assert bert._load_confusion_sets(path) == {
        "three": ["three", "tree"],
        "tree": ["three", "tree"],
        "their": ["their", "there"],
        "there": ["their", "there", "they"],
        "they": ["there", "they"],
    }
    with pytest.raises(ValueError):
        bert._load_confusion_sets([["their"]])
    with pytest.raises(TypeError):
        bert._load_confusion_sets(None)
