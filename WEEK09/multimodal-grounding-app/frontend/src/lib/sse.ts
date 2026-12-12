/**
 * Spec-compliant Server-Sent Events parser over a fetch() body.
 *
 * Native EventSource only supports GET without a body, so it can't send
 * multipart uploads. We POST with fetch and parse the text/event-stream here.
 */

export interface SSEMessage {
  event: string;
  data: string;
  id: string | null;
}

export async function* parseSSEStream(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<SSEMessage, void, undefined> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8"); // stream:true keeps multi-byte chars split across chunks intact
  let buffer = "";
  let eventName = "";
  let dataLines: string[] = [];
  let lastId: string | null = null;
  let finished = false;

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        finished = true;
        break; // per spec, an un-terminated trailing event is discarded
      }
      buffer += decoder.decode(value, { stream: true });

      // A CRLF pair may straddle two chunks; hold a trailing CR back so it
      // isn't treated as its own line terminator (which would dispatch early).
      let carry = "";
      if (buffer.endsWith("\r")) {
        carry = "\r";
        buffer = buffer.slice(0, -1);
      }
      const lines = buffer.split(/\r\n|\r|\n/);
      buffer = (lines.pop() ?? "") + carry;

      for (const line of lines) {
        if (line === "") {
          if (dataLines.length > 0) {
            yield { event: eventName || "message", data: dataLines.join("\n"), id: lastId };
          }
          eventName = "";
          dataLines = [];
          continue;
        }
        if (line.startsWith(":")) continue; // comment / keep-alive ping

        const colon = line.indexOf(":");
        const field = colon === -1 ? line : line.slice(0, colon);
        let value = colon === -1 ? "" : line.slice(colon + 1);
        if (value.startsWith(" ")) value = value.slice(1);

        switch (field) {
          case "event":
            eventName = value;
            break;
          case "data":
            dataLines.push(value);
            break;
          case "id":
            if (!value.includes("\0")) lastId = value;
            break;
          default:
            break; // "retry" and unknown fields are ignored
        }
      }
    }
  } finally {
    if (!finished) await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
