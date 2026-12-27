"""Tiny SMTP sink, uploaded into the VM and started by a task's config:

    python /home/user/.cua22smtp/sink.py 2525 /home/user/.cua22smtp/outbox.mbox

Accepts every message (no auth, no TLS) and appends it to an mbox file, with an extra
X-Cua22-Rcpt header holding the SMTP envelope recipients (so Bcc is visible). Standard library
only (the VM's python 3.10), no Flask/Werkzeug."""
import os
import socketserver
import sys
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 2525
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/user/.cua22smtp/outbox.mbox"


class Handler(socketserver.StreamRequestHandler):
    def w(self, s):
        self.wfile.write((s + "\r\n").encode())

    def handle(self):
        self.w("220 cua22 sink ESMTP")
        rcpt = []
        while True:
            line = self.rfile.readline()
            if not line:
                return
            cmd = line.decode("utf-8", "replace").strip()
            up = cmd.upper()
            if up.startswith("EHLO"):
                self.w("250-cua22")
                self.w("250-SIZE 52428800")
                self.w("250 8BITMIME")
            elif up.startswith("HELO"):
                self.w("250 cua22")
            elif up.startswith("MAIL FROM"):
                rcpt = []
                self.w("250 OK")
            elif up.startswith("RCPT TO"):
                rcpt.append(cmd.split(":", 1)[1].strip().split()[0].strip("<>"))
                self.w("250 OK")
            elif up == "DATA":
                self.w("354 End data with <CR><LF>.<CR><LF>")
                buf = []
                while True:
                    ln = self.rfile.readline()
                    if not ln or ln in (b".\r\n", b".\n"):
                        break
                    if ln.startswith(b".."):
                        ln = ln[1:]
                    buf.append(ln)
                msg = b"".join(buf).replace(b"\r\n", b"\n")
                with open(OUT, "ab") as f:
                    f.write(b"From cua22-sink " + time.asctime().encode() + b"\n")
                    f.write(b"X-Cua22-Rcpt: " + ", ".join(rcpt).encode() + b"\n")
                    for ln in msg.split(b"\n"):
                        if ln.startswith(b"From "):
                            ln = b">" + ln
                        f.write(ln + b"\n")
                    f.write(b"\n")
                self.w("250 OK queued")
            elif up.startswith("QUIT"):
                self.w("221 bye")
                return
            else:  # RSET, NOOP, anything else
                self.w("250 OK")


if __name__ == "__main__":
    for var in ("WERKZEUG_SERVER_FD", "WERKZEUG_RUN_MAIN"):
        os.environ.pop(var, None)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "ab").close()
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer(("127.0.0.1", PORT), Handler).serve_forever()
