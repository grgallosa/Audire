import { useMemo } from "react";

import { detectWindowRole } from "./lib/ipc";
import { OperatorApp } from "./components/OperatorApp";
import { OutputApp } from "./components/OutputApp";

export function App() {
  const role = useMemo(() => detectWindowRole(), []);
  return role === "output" ? <OutputApp /> : <OperatorApp />;
}
