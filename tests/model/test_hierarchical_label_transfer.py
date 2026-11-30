import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from cellmapper.model.cellmapper import CellMapper

LABELS = np.array(["Cortex", "Forebrain", "Hindbrain", "Thalamus"])
CHILDREN = {"Brain": ["Forebrain", "Hindbrain"], "Forebrain": ["Cortex", "Thalamus"]}
INCLUDES = {
    "Forebrain": ["Forebrain", "Cortex", "Thalamus"],
    "Hindbrain": ["Hindbrain"],
    "Cortex": ["Cortex"],
    "Thalamus": ["Thalamus"],
}
# vote shares per query cell, columns as LABELS
SHARES = {
    "leaf": [0.8, 0.0, 0.1, 0.1],  # Forebrain 0.9 > 0.5, Cortex 0.8 > 0.45
    "threshold_stop": [0.35, 0.2, 0.2, 0.25],  # Forebrain 0.8, but Cortex 0.35 <= 0.4
    "empty_branch": [0.0, 0.9, 0.1, 0.0],  # all of Forebrain's votes on its own label
    "no_votes": [0.0, 0.0, 0.0, 0.0],
    "tie": [0.3, 0.1, 0.3, 0.3],  # Forebrain 0.7; Cortex and Thalamus tie
}


def mapper(monkeypatch, shares=SHARES):
    query = ad.AnnData(obs=pd.DataFrame(index=list(shares)))
    cmap = CellMapper(query=query, reference=ad.AnnData(obs=pd.DataFrame(index=["r0"])))
    ytab = csr_matrix(np.array(list(shares.values()), dtype=np.float32))
    monkeypatch.setattr(cmap, "_vote_shares", lambda *args, **kwargs: (ytab, LABELS))
    return cmap


def test_majority_stop(monkeypatch):
    cmap = mapper(monkeypatch)
    cmap.map_obs_hierarchical("region", CHILDREN, INCLUDES)
    pred, conf = cmap.query.obs["region_pred"], cmap.query.obs["region_conf"]
    assert pred["leaf"] == "Cortex" and conf["leaf"] == pytest.approx(0.8)
    assert pred["threshold_stop"] == "Forebrain" and conf["threshold_stop"] == pytest.approx(0.8)
    # an idxmax over Forebrain's all-zero children would pick Cortex
    assert pred["empty_branch"] == "Forebrain" and conf["empty_branch"] == pytest.approx(0.9)
    assert pd.isna(pred["no_votes"]) and conf["no_votes"] == 0
    assert pred["tie"] == "Forebrain"


def test_lower_threshold_walks_deeper_but_stops_at_ties(monkeypatch):
    cmap = mapper(monkeypatch)
    cmap.map_obs_hierarchical("region", CHILDREN, INCLUDES, threshold=0.4)
    pred = cmap.query.obs["region_pred"]
    assert pred["threshold_stop"] == "Cortex"
    assert pred["tie"] == "Forebrain"


def test_order_of_the_hierarchy_does_not_matter(monkeypatch):
    calls = []
    for children in (CHILDREN, {k: v[::-1] for k, v in reversed(CHILDREN.items())}):
        cmap = mapper(monkeypatch)
        cmap.map_obs_hierarchical("region", children, dict(reversed(INCLUDES.items())))
        calls.append(cmap.query.obs["region_pred"].astype(str).tolist())
    assert calls[0] == calls[1]


@pytest.mark.parametrize(
    ("children", "includes", "match"),
    [
        ({"Brain": ["A"], "Other": ["B"]}, {"A": ["A"], "B": ["B"]}, "exactly one root"),
        ({"Brain": ["A", "B"], "A": ["B"]}, {"A": ["A"], "B": ["B"]}, "at most one parent"),
        ({"Brain": ["A", "B"]}, {"A": ["A"]}, "lacks the nodes"),
    ],
)
def test_invalid_hierarchies(monkeypatch, children, includes, match):
    with pytest.raises(ValueError, match=match):
        mapper(monkeypatch).map_obs_hierarchical("region", children, includes)


def test_reference_without_labels_and_postfixes_for_evaluation():
    """A reference column without labels gives missing calls; the postfixes are set as by map_obs."""
    rng = np.random.default_rng(0)
    reference = ad.AnnData(
        obs=pd.DataFrame({"region": pd.Categorical([np.nan] * 40)}, index=[f"r{i}" for i in range(40)])
    )
    reference.obsm["X_pca"] = rng.normal(size=(40, 3))
    query = ad.AnnData(obs=pd.DataFrame(index=[f"q{i}" for i in range(10)]))
    query.obsm["X_pca"] = rng.normal(size=(10, 3))
    cmap = CellMapper(query=query, reference=reference)
    cmap.compute_neighbors(n_neighbors=5, use_rep="X_pca", knn_method="sklearn")
    cmap.compute_mapping_matrix(kernel_method="gauss")
    cmap.map_obs_hierarchical("region", CHILDREN, INCLUDES, prediction_postfix="_hier")
    assert cmap.query.obs["region_hier"].isna().all() and (cmap.query.obs["region_conf"] == 0).all()
    assert (cmap.prediction_postfix, cmap.confidence_postfix) == ("_hier", "_conf")
