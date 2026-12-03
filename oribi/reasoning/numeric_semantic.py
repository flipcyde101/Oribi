"""Conservative numeric meanings, independent of the broad column role."""

from collections.abc import Mapping
from dataclasses import replace

from ..models.evidence import Evidence, SemanticContext
from ..models.profile import StatisticsContext
from ..profiling.observations import ColumnObservation
from .semantic import column_name_words

_TYPES = {"latitude", "longitude", "count", "identifier", "summary_statistic"}
_AXES = {"latitude": "latitude", "lat": "latitude", "longitude": "longitude", "lon": "longitude", "lng": "longitude"}
_AXIS_UNITS = {"deg", "degree", "degrees"}
_CATEGORY_WORDS = {"category", "categories", "class", "code", "codes", "label", "labels", "tier"}


def _axis(name: str) -> tuple[str, tuple[str, ...]] | None:
    words = column_name_words(name)
    if words and words[-1] in _AXIS_UNITS:
        words.pop()
    if words and words[-1] in _AXES:
        return _AXES[words[-1]], tuple(words[:-1])
    return None


def _usable(obs: ColumnObservation, stats: StatisticsContext) -> bool:
    total = len(obs.series)
    observed = total - stats.missing_count
    return (
        obs.logical_type == "numeric"
        and obs.distinct_count_exact
        and observed >= 3
        and stats.missing_count * 4 <= total
        and obs.finite_count == observed
        and stats.distinct_count >= 2
    )


def _within_axis(stats: StatisticsContext, axis: str) -> bool:
    limit = 90 if axis == "latitude" else 180
    return stats.minimum is not None and stats.maximum is not None and -limit <= stats.minimum <= stats.maximum <= limit


def _paired_axis(
    name: str,
    axis: str,
    prefix: tuple[str, ...],
    observations: Mapping[str, ColumnObservation],
    stats: Mapping[str, StatisticsContext],
    declared: Mapping[str, object],
    axes: Mapping[tuple[str, tuple[str, ...]], list[str]],
) -> bool:
    other_axis = "longitude" if axis == "latitude" else "latitude"
    obs = observations[name]
    for other_name in axes.get((other_axis, prefix), []):
        other = observations[other_name]
        if other_name in declared and declared[other_name] != other_axis:
            continue
        if not _usable(other, stats[other_name]) or not _within_axis(stats[other_name], other_axis):
            continue
        if int((obs.series.notna() & other.series.notna()).sum()) >= 3:
            return True
    return False


def infer_numeric_types(
    observations: Mapping[str, ColumnObservation],
    stats: Mapping[str, StatisticsContext],
    semantics: Mapping[str, SemanticContext],
    declared: Mapping[str, object],
) -> dict[str, SemanticContext]:
    result = dict(semantics)
    axes: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for name in observations:
        axis_info = _axis(name)
        if axis_info:
            axes.setdefault(axis_info, []).append(name)
    for name, obs in observations.items():
        if obs.logical_type != "numeric":
            continue
        words = column_name_words(name)
        word_set = set(words)
        axis_info = _axis(name)
        signals: set[str] = set()
        if axis_info:
            signals.add(axis_info[0])
        if {"count", "counts"} & word_set or words == ["population"]:
            signals.add("count")
        if "id" in word_set or (len(words) >= 2 and words[-1] == "key"):
            signals.add("identifier")
        summary = next((item for item in semantics[name].evidence if item.code == "summary_statistic"), None)
        if summary:
            signals.add("summary_statistic")

        is_declared = name in declared
        declaration = declared.get(name)
        if is_declared:
            if not isinstance(declaration, str) or declaration not in _TYPES:
                result[name] = replace(semantics[name], semantic_type_evidence=(
                    Evidence("semantic_type_unsupported", "Source semantic type is unsupported"),
                ))
                continue
            signals.add(declaration)
        if len(signals) > 1:
            result[name] = replace(semantics[name], semantic_type_evidence=(
                Evidence("semantic_type_conflict", "Signals for numeric meaning conflict"),
            ))
            continue
        if len(signals) != 1 or not _usable(obs, stats[name]):
            continue
        meaning = next(iter(signals))
        if word_set & _CATEGORY_WORDS:
            continue
        if not is_declared and meaning == "count" and words[-1:] not in (["count"], ["counts"], ["population"]):
            continue
        if not is_declared and meaning == "identifier" and words[-1:] not in (["id"], ["key"]):
            continue
        code_like = len(obs.series) >= 20 and obs.distinct_count <= 3 and obs.distinct_count / len(obs.series) <= .15
        if meaning in {"count", "identifier"}:
            if not is_declared and (code_like or obs.distinct_count < 3):
                continue
            if stats[name].negative_count or not all(value == int(value) for value in obs.series.dropna()):
                continue
        if meaning in {"latitude", "longitude"}:
            if not _within_axis(stats[name], meaning):
                continue
            if not is_declared and (
                axis_info is None
                or not _paired_axis(name, meaning, axis_info[1], observations, stats, declared, axes)
            ):
                continue
        if meaning == "summary_statistic" and obs.distinct_count < 3 and not is_declared:
            continue
        from_source = is_declared or (
            meaning == "summary_statistic" and summary is not None and summary.details.get("declared") is True
        )
        basis = (
            Evidence("semantic_type_declared", "Source metadata declares this numeric meaning")
            if from_source else
            Evidence("semantic_type_name_hint", "The column name suggests this numeric meaning")
        )
        if meaning in {"count", "identifier"}:
            domain = Evidence("semantic_type_whole_nonnegative", "All observed values are finite non-negative whole numbers")
        elif meaning in {"latitude", "longitude"}:
            domain = Evidence("semantic_type_axis_range", "Observed values are finite and within the axis range")
        else:
            domain = Evidence("semantic_type_numeric_values", "Observed values are finite numeric values")
        evidence: tuple[Evidence, ...] = (basis, domain)
        if meaning in {"latitude", "longitude"} and not is_declared:
            evidence += (Evidence("semantic_type_axis_pair", "A matching axis has at least three jointly observed values"),)
        result[name] = replace(semantics[name], semantic_type=meaning, semantic_type_evidence=evidence)
    return result
