"""Shared optional metadata contract for ESPN play-by-play and training releases."""

from typing import Any

import polars as pl

PLAY_METADATA = ("mediaId", "teamParticipants")


class PlayMetadataError(TypeError):
    """A release containing these fields must not silently skip the affected game."""


def validate_play_metadata(plays: list[dict[str, Any]]) -> None:
    """Reject unexpected shapes before inference can silently stringify mixed scalars."""
    for play in plays:
        media = play.get("mediaId")
        if media is not None and not isinstance(media, str):
            raise PlayMetadataError(f"play {play.get('id')}: mediaId must be text or null")
        teams = play.get("teamParticipants")
        if teams is not None and (
            not isinstance(teams, list) or any(not isinstance(team, dict) for team in teams)
        ):
            raise PlayMetadataError(f"play {play.get('id')}: teamParticipants must be a list of objects or null")


def pin_play_metadata(frame: pl.DataFrame) -> pl.DataFrame:
    """Restore string types lost in final.json after nested cells have been encoded.

    sdv-py #2166 supplies a nullable mediaId even in games without a media clip.
    JSON nulls have no type, so a whole season can otherwise ship a Null column.
    Preserve legacy omissions and never stringify a malformed scalar.
    """
    casts = []
    for name in PLAY_METADATA:
        if name not in frame:
            continue
        dtype = frame[name].dtype
        if dtype == pl.Null:
            casts.append(pl.col(name).cast(pl.String))
        elif dtype != pl.String:
            raise PlayMetadataError(f"{name} must be text or null after JSON encoding, got {dtype}")
    return frame.with_columns(casts) if casts else frame
