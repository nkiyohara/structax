import Lean
import Structax

open Lean

-- Follow the reference's own import graph, even if a candidate drops an edge.
partial def frozenImports (pin path : String) (seen : NameSet) : IO NameSet := do
  let source ← IO.Process.run { cmd := "git", args := #["show", s!"{pin}:{path}"] }
  let (imports, _, messages) ← Elab.parseImports source
  if messages.hasErrors then throw <| IO.userError s!"invalid header: {path}"
  let mut result := seen
  for i in imports do
    if (`Structax).isPrefixOf i.module && !result.contains i.module then
      let file := "lean/" ++ i.module.toString.replace "." "/" ++ ".lean"
      result ← frozenImports pin file (result.insert i.module)
  return result

-- Keep type dependencies separate: an evaluator must consume the syntax,
-- and a soundness statement must actually reach the execution semantics.
set_option maxHeartbeats 0 in
run_cmd do
  let some pin ← IO.getEnv "COMPARATOR" | throwError "missing reference"
  for mod in ← frozenImports pin "scripts/comparator/Challenge.lean" {} do
    IO.println s!"frozen\t{mod}"
  let env ← getEnv
  for (mod, data) in env.header.moduleNames.zip env.header.moduleData do
    if (`Structax).isPrefixOf mod then
      IO.println s!"module\t{mod}"
      for decl in data.constants do
        if let .inductInfo _ := decl then
          unless isStructure env decl.name do
            IO.println s!"syntax\t{mod}\t{decl.name}"
        if decl.isDefinition || decl.isTheorem then
          let kind := if decl.isTheorem then "theorem" else "def"
          let types := decl.type.getUsedConstantsAsSet
          let refs := if decl.isTheorem then types else decl.getUsedConstantsAsSet
          for ref in refs do
            if let some idx := env.getModuleIdxFor? ref then
              if (`Structax).isPrefixOf env.header.moduleNames[idx]! then
                IO.println s!"{kind}\t{mod}\t{decl.name}\t{ref}\t{types.contains ref}"
