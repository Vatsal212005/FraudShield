"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import { type Dataset, type Protocol, reportSchema } from "./types";

export const useReport = (dataset: Dataset, protocol: Protocol) => useQuery({
  queryKey: ["benchmark", dataset, ["ieee", "handbook", "elliptic_tx"].includes(dataset) ? protocol : ""],
  queryFn: ({ signal }) => api("v1/models/comparisons", benchmarkParams(dataset, protocol), reportSchema, signal),
  staleTime: 5 * 60 * 1000,
});
export const bothProtocols = (dataset: Dataset) => ["ieee", "handbook", "elliptic_tx"].includes(dataset);
export const benchmarkParams = (dataset: Dataset, protocol: Protocol) => ({ dataset,
  protocol: bothProtocols(dataset) ? protocol : undefined });
