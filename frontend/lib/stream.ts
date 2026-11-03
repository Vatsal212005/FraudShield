"use client";
import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { service } from "./api";
import { scoreSchema } from "./types";

export function useTransactionsStream(stream: string, cursor: number | undefined, paused: boolean) {
  const client = useQueryClient();
  const [connection, setConnection] = useState<{ stream: string; connected: boolean }>();
  const cursors = useRef(new Map<string, number>());
  useEffect(() => {
    if (paused || cursor === undefined) return;
    const source = new EventSource(service("v1/stream", { stream, after_seq: cursors.current.get(stream) ?? cursor }));
    let update: ReturnType<typeof setTimeout> | undefined;
    const status = () => setConnection({ stream, connected: source.readyState === EventSource.OPEN });
    source.onopen = status;
    source.onerror = status;
    source.addEventListener("transaction", event => {
      try {
        const parsed = scoreSchema.safeParse(JSON.parse(event.data));
        if (!parsed.success) return;
        cursors.current.set(stream, parsed.data.seq);
        if (update === undefined) update = setTimeout(() => {
          update = undefined;
          void client.invalidateQueries({ queryKey: ["records", stream] });
        }, 400);
      } catch { /* malformed messages never move the cursor */ }
    });
    return () => {
      source.close();
      clearTimeout(update);
    };
  }, [client, cursor, paused, stream]);
  return paused ? "Paused" : connection?.stream === stream && connection.connected ? "Streaming" : "Connecting";
}
