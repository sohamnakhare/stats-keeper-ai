import assert from "node:assert/strict";
import test from "node:test";
import { parseSdpMediaSections } from "../src/sdp.ts";

test("parseSdpMediaSections extracts audio and video mids in order", () => {
  const sdp = [
    "v=0",
    "o=- 0 0 IN IP4 127.0.0.1",
    "s=-",
    "m=video 9 UDP/TLS/RTP/SAVPF 96",
    "c=IN IP4 0.0.0.0",
    "a=mid:0",
    "m=audio 9 UDP/TLS/RTP/SAVPF 111",
    "c=IN IP4 0.0.0.0",
    "a=mid:1",
  ].join("\r\n");

  assert.deepEqual(parseSdpMediaSections(sdp), [
    { kind: "video", mid: "0" },
    { kind: "audio", mid: "1" },
  ]);
});

test("parseSdpMediaSections ignores non-av sections and missing mids", () => {
  const sdp = [
    "v=0",
    "m=application 9 UDP/DTLS/SCTP webrtc-datachannel",
    "a=mid:data",
    "m=video 9 UDP/TLS/RTP/SAVPF 96",
    "m=audio 9 UDP/TLS/RTP/SAVPF 111",
    "a=mid:audio-0",
  ].join("\n");

  assert.deepEqual(parseSdpMediaSections(sdp), [
    { kind: "audio", mid: "audio-0" },
  ]);
});
