"""Smoke-test the live app: it is ready, serves the expected model version and predicts.

Checks:
  1. /ready returns 200
  2. /model-info reports the expected model version. By default that is the version
     the registry's champion alias points to (needs the MLFLOW_* env vars);
     --expect-version overrides it. With --expect-commit, the deployed commit is checked too.
  3. a real prediction returns a well-formed answer with the expected intent
  4. an empty message is rejected with HTTP 422

Used by the CD workflow after each deploy (and later by CT refresh and rollback).

Usage:
    python scripts/smoke_test.py https://<app>.onrender.com [--expect-commit SHA] [--expect-version N]
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

SAMPLE_TEXT, SAMPLE_INTENT = "my card has not arrived yet", "card_arrival"


def call(url: str, payload: dict | None = None) -> tuple[int, object]:
    """GET (or POST when payload is given); return (HTTP status, parsed JSON body or None)."""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", "User-Agent": "smoke-test"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as exc:
        return exc.code, None


def champion_version(model_name: str) -> str:
    # imported here: mlflow is only needed when the expected version comes from the registry
    from mlflow import MlflowClient

    return str(MlflowClient().get_model_version_by_alias(model_name, "champion").version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url", help="base URL of the app, without a trailing slash")
    parser.add_argument("--expect-version", help="expected model version (default: registry champion)")
    parser.add_argument("--expect-commit", help="expected deployed git commit")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    failures = []

    def check(ok: bool, message: str) -> None:
        print(("PASS  " if ok else "FAIL  ") + message)
        if not ok:
            failures.append(message)

    status, _ = call(f"{url}/ready")
    check(status == 200, f"/ready returns 200 (got {status})")

    status, info = call(f"{url}/model-info")
    check(status == 200 and isinstance(info, dict), f"/model-info returns 200 (got {status})")
    info = info if isinstance(info, dict) else {}
    print(f"      model-info: {info}")

    expected = args.expect_version or champion_version(info.get("model_name", ""))
    check(str(info.get("model_version")) == str(expected),
          f"serves model version {expected} (app reports {info.get('model_version')})")
    if args.expect_commit:
        check(info.get("git_commit") == args.expect_commit,
              f"runs commit {args.expect_commit} (app reports {info.get('git_commit')})")

    status, body = call(f"{url}/api/classify", {"text": SAMPLE_TEXT})
    body = body if isinstance(body, dict) else {}
    check(status == 200, f"prediction returns 200 (got {status})")
    check(set(body) == {"intent", "confidence", "top"}, f"prediction has the expected fields ({sorted(body)})")
    check(0.0 <= float(body.get("confidence", -1)) <= 1.0, f"confidence is in [0, 1] ({body.get('confidence')})")
    check(body.get("intent") == SAMPLE_INTENT,
          f"'{SAMPLE_TEXT}' -> {SAMPLE_INTENT} (got {body.get('intent')})")

    status, _ = call(f"{url}/api/classify", {"text": ""})
    check(status == 422, f"empty text is rejected with 422 (got {status})")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write("## Live smoke test\n| | |\n|---|---|\n")
            fh.write(f"| URL | {url} |\n| Model | {info.get('model_name')} v{info.get('model_version')} |\n")
            fh.write(f"| Commit | {info.get('git_commit')} |\n")
            fh.write(f"| Result | {'passed' if not failures else 'FAILED: ' + '; '.join(failures)} |\n")

    if failures:
        sys.exit(f"{len(failures)} smoke check(s) failed")
    print("all smoke checks passed")


if __name__ == "__main__":
    main()
