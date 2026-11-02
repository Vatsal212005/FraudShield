"use client";
import { useSearchParams } from "next/navigation";
import { useWorkspace } from "./workspace";

export function useScopedStream() {
  const current = useWorkspace(state => state.stream);
  return useSearchParams().get("stream") || current;
}
