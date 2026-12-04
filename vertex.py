"""Run run.py with the model served by Vertex AI. Not part of the method.

    python3 vertex.py <gcp-project> [run.py arguments]

The harness speaks the Gemini Developer API and authenticates with an API key. Vertex AI
serves the same model in the same wire format, but behind another URL, with an OAuth
token instead of a key, and it answers HTTP 400 unless the results of one turn's tool
calls arrive together in one turn, where the harness sends one turn per result. This
launcher adapts the harness's one network function to those three differences for the
lifetime of the process and then runs run.py as it is: no other file is edited and the
model receives the same content. The token comes from the local gcloud login.
"""

import os
import subprocess
import sys
import threading
import time

import run
from spartacus import provider

ENDPOINT = "https://aiplatform.googleapis.com/v1/projects/%s/locations/global/publishers/google/models"
TOKEN_SECONDS = 120  # gcloud returns its cached token until 300 s before that token expires


def access_token():
    return subprocess.run(["gcloud", "auth", "print-access-token"], check=True,
                          capture_output=True, text=True).stdout.strip()


def group_tool_results(contents):
    """Merge each run of consecutive tool-result turns into a single turn."""
    grouped = []
    for turn in contents:
        if _is_tool_result(turn) and grouped and _is_tool_result(grouped[-1]):
            grouped[-1] = {"role": "user", "parts": grouped[-1]["parts"] + turn["parts"]}
        else:
            grouped.append(turn)
    return grouped


def _is_tool_result(turn):
    return bool(turn["parts"]) and "functionResponse" in turn["parts"][0]


def route_to_vertex(project):
    """Send the harness's Gemini requests to ``project`` on Vertex AI, with a gcloud token."""
    provider.API_ROOT = ENDPOINT % project
    os.environ.setdefault("GEMINI_API_KEY", "unused-on-vertex")  # run.py and the harness ask for one
    post, token = provider._post, [access_token()]

    def keep_token_fresh():  # in the background, so that no model request waits for gcloud
        while True:
            time.sleep(TOKEN_SECONDS)
            try:
                token[0] = access_token()
            except subprocess.CalledProcessError as error:
                print("gcloud token refresh failed, keeping the last token: %s"
                      % error.stderr.strip()[:300], flush=True)

    def post_to_vertex(url, body, headers, retries=5):
        body = dict(body, contents=group_tool_results(body["contents"]))
        return post(url.split("?", 1)[0], body, {"Authorization": "Bearer " + token[0]}, retries)

    threading.Thread(target=keep_token_fresh, daemon=True).start()
    provider._post = post_to_vertex


if __name__ == "__main__":
    route_to_vertex(sys.argv[1])
    run.main(sys.argv[2:])
