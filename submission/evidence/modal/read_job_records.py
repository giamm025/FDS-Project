"""Read image, resource and call metadata for one Modal function."""

import argparse
import asyncio
from datetime import datetime, timezone
import json

from google.protobuf.timestamp_pb2 import Timestamp
from modal.client import _Client
from modal_proto import api_pb2


def utc(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat() if value else None


def timestamp(text):
    date = datetime.fromisoformat(text)
    if date.tzinfo is None:
        raise ValueError("Supply a time zone, for example 2026-11-29T11:00:00Z")
    value = Timestamp()
    value.FromDatetime(date)
    return value


async def read_records(function_id, since, until):
    client = await _Client.from_env()
    # Read-only metadata from the workspace. No serialized inputs or secret data.
    details = await client._stub.FunctionGetById(api_pb2.FunctionGetByIdRequest(function_id=function_id))
    variants = [item.function for item in details.function.ranked_functions]
    response = {
        "function_id": function_id,
        "images": sorted({item.image_id for item in variants if item.image_id}),
        "function_names": sorted({item.function_name for item in variants if item.function_name}),
        "resource_requests": [
            {"cpu": item.resources.milli_cpu / 1000, "memory_mib": item.resources.memory_mb,
             "ephemeral_disk_mib": item.resources.ephemeral_disk_mb or None,
             "gpu_count": item.resources.gpu_config.count}
            for item in variants
        ],
    }
    request = api_pb2.FunctionCallFetchRequest(function_id=function_id, all_variants=True)
    if since and until:
        request.range.since.CopyFrom(timestamp(since))
        request.range.until.CopyFrom(timestamp(until))
        request.range.limit = 100
    else:
        request.tail.count = 25
    try:
        calls = await client._stub.FunctionCallFetch(request)
    except Exception as error:
        response["call_fetch_error"] = type(error).__name__
        return response

    response["inputs"] = [
        {"function_call_id": item.function_call_id, "container_id": item.container_id or None,
         "status": api_pb2.FunctionCallInputStatus.Name(item.status),
         "enqueued_utc": item.enqueued_at.ToJsonString() if item.HasField("enqueued_at") else None,
         "started_utc": item.started_at.ToJsonString() if item.HasField("started_at") else None,
         "startup_seconds": item.startup_time_seconds if item.HasField("startup_time_seconds") else None,
         "execution_seconds": item.execution_time_seconds if item.HasField("execution_time_seconds") else None}
        for item in calls.function_call_inputs
    ]
    response["containers"] = {}
    for container_id in sorted({item.container_id for item in calls.function_call_inputs if item.container_id}):
        try:
            container = await client._stub.TaskGetInfo(api_pb2.TaskGetInfoRequest(task_id=container_id))
            response["containers"][container_id] = {
                "app_id": container.app_id, "enqueued_utc": utc(container.info.enqueued_at),
                "ready_utc": utc(container.info.started_at), "finished_utc": utc(container.info.finished_at),
                "gpu_type": container.info.gpu_type or None,
            }
        except Exception as error:
            response["containers"][container_id] = {"error": type(error).__name__}
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("function_id", help="Modal function identifier, fu-…")
    parser.add_argument("--since", help="First input enqueue time (ISO 8601 with time zone)")
    parser.add_argument("--until", help="Exclusive input enqueue cutoff (ISO 8601 with time zone)")
    args = parser.parse_args()
    if not args.function_id.startswith("fu-") or not args.function_id[3:].isalnum():
        parser.error("Expected a single function ID beginning with fu-")
    if bool(args.since) != bool(args.until):
        parser.error("Use --since and --until together")
    print(json.dumps(asyncio.run(read_records(args.function_id, args.since, args.until)), indent=2))


if __name__ == "__main__":
    main()
