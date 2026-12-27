"""A stand-in for vLLM's completions endpoint, with the response fields that version 0.36 sends."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

END = 248044
IM_END = 248046


def choice(index, text, tokens=(1, 2), ending=(END,), reason="stop", logprobs=None):
    tokens = [*tokens, *ending]
    return {"index": index, "text": text, "finish_reason": reason, "token_ids": tokens,
            "logprobs": {"token_logprobs": logprobs or [-0.5] * len(tokens)}}


class FakeServer:
    def __init__(self, answer, models=("Nabu-2B", "sha256:abc")):
        self.requests, self.headers = [], []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.headers.append(dict(self.headers))
                self.reply(200, {"data": [{"id": name} for name in models]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                result = answer(body, len(fake.requests))
                if result is None:
                    self.close_connection = True  # Drop the connection without an answer.
                elif isinstance(result, tuple):
                    self.reply(*result)
                else:
                    self.reply(200, {"choices": result})

            def log_message(self, *args):
                pass
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def __enter__(self):
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.http.shutdown()
        self.http.server_close()
