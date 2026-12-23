import { createContext, useContext, useEffect, useState } from "react";
import { getModelInfo } from "../services/api.js";

const Ctx = createContext({ info: null, failed: false });

/** One shared, periodically refreshed copy of /api/model for the nav status and the pages. */
export function ModelInfoProvider({ children }) {
  const [state, setState] = useState({ info: null, failed: false });

  useEffect(() => {
    let alive = true;
    const load = () =>
      getModelInfo()
        .then((info) => alive && setState({ info, failed: false }))
        .catch(() => alive && setState((s) => ({ ...s, failed: true })));
    load();
    const id = setInterval(load, 10000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  return <Ctx.Provider value={state}>{children}</Ctx.Provider>;
}

export const useModelInfo = () => useContext(Ctx);
