"""Read-only access to the shared R2 lake written by nhldata_integrations_datawarehouse."""

import json
import os
from dataclasses import dataclass

import boto3

# Folder in the bucket where the warehouse repo writes one JSON file per game.
PLAY_BY_PLAY_PREFIX = "nhl/play_by_play/"


@dataclass(frozen=True)
class LakeObject:
    """A file in the lake: its key (path) and ETag (changes whenever the file's contents change)."""

    key: str
    etag: str


def _client():
    """An S3 client pointed at Cloudflare R2 (R2 speaks the S3 API), using credentials from .env."""
    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def list_play_by_play() -> list[LakeObject]:
    """Every play-by-play file in the lake, with its ETag.

    Listing is cheap (1 request per 1,000 files); file bodies are only
    downloaded for keys whose ETag changed since the last run.
    """
    # list_objects_v2 returns at most 1,000 keys per call; the paginator
    # keeps calling until every page has been read.
    paginator = _client().get_paginator("list_objects_v2")
    objects = []
    for page in paginator.paginate(Bucket=os.environ["R2_BUCKET"], Prefix=PLAY_BY_PLAY_PREFIX):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".json"):
                objects.append(LakeObject(key=obj["Key"], etag=obj["ETag"].strip('"')))
    return objects


def read_json(key: str) -> tuple[dict, str | None]:
    """The file's JSON and its pulled_at metadata (set by the ingestion pipeline)."""
    resp = _client().get_object(Bucket=os.environ["R2_BUCKET"], Key=key)
    return json.loads(resp["Body"].read()), resp.get("Metadata", {}).get("pulled_at")
