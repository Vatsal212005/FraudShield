import { create } from "zustand";

type Workspace = {
  stream: string; setStream: (stream: string) => void;
  analyst: string; setAnalyst: (analyst: string) => void;
};
export const useWorkspace = create<Workspace>(set => ({
  stream: "live", setStream: stream => {
    if (typeof window !== "undefined") window.localStorage.setItem("fraudshield-stream", stream);
    set({ stream });
  },
  analyst: "fraud-analyst", setAnalyst: analyst => set({ analyst }),
}));
