"""Lo que el clasificador del filtro usa por debajo: señales del texto y ataques de ejemplo."""
import pytest

from octomatrix.data.adversarial import ATTACKS, split_payloads
from octomatrix.data.schema import ATTACK_TYPES
from octomatrix.features import FEATURE_NAMES, SecurityFeatures, extract_one, shannon_entropy


def test_shannon_entropy():
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == pytest.approx(1.0)
    assert shannon_entropy("abcd") == pytest.approx(2.0)


def test_security_features_shape_and_signals():
    X = SecurityFeatures().fit_transform(["GET /a", "GET /x?q=' OR 1=1 UNION SELECT * FROM users--"])
    assert X.shape == (2, len(FEATURE_NAMES))
    f = dict(zip(FEATURE_NAMES, X[1]))
    assert f["re_sql_keywords"] >= 2  # UNION, SELECT
    assert f["re_sql_tautology"] >= 1
    assert f["re_sql_comment"] >= 1
    assert dict(zip(FEATURE_NAMES, X[0]))["re_sql_keywords"] == 0


def test_security_features_ratios_and_maxrun():
    f = dict(zip(FEATURE_NAMES, extract_one("AAAAbb12 ")))
    assert f["length"] == 9
    assert f["max_run"] == 4
    assert f["digit_ratio"] == pytest.approx(2 / 9)
    assert f["whitespace_ratio"] == pytest.approx(1 / 9)


def test_split_payloads_disjoint_and_covers():
    for payloads in ATTACKS.values():
        tr = split_payloads(payloads, "train")
        ho = split_payloads(payloads, "holdout")
        assert set(tr).isdisjoint(ho)
        assert set(tr) | set(ho) == set(payloads)
        assert tr  # train nunca vacío


def test_ataques_de_ejemplo_tienen_tipo_conocido():
    assert set(ATTACKS) <= ATTACK_TYPES
