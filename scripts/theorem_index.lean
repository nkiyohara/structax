import Structax
open Lean

-- Emit the names and owning modules from the elaborated library. Lean also
-- represents auxiliary lemmas as theorems. The public inventory is narrower.
set_option maxHeartbeats 0 in
run_cmd do
  let env ← getEnv
  for (mod, data) in env.header.moduleNames.zip env.header.moduleData do
    if (`Structax).isPrefixOf mod then
      for decl in data.constants do
        if decl.isTheorem && (`Structax).isPrefixOf decl.name then
          IO.println s!"{decl.name}\t{mod}"
