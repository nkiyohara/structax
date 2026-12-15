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

-- Collect consumed types separately from types merely constructed or mentioned
-- in a proof. Neither the definition nor its argument needs a conventional name.
partial def arguments : Expr → List Name
  | .forallE _ dom body _ =>
    dom.getAppFn.constName?.toList ++ arguments body
  | _ => []

-- Only conclusions can establish a bridge. Never pool the constants of two
-- conjuncts, or treat an assumption or reflexive equality as a proof of agreement.
partial def equations (e : Expr) : IO Unit := do
  let e := e.getForallBody
  if e.isAppOfArity ``And 2 then
    for part in e.getAppArgs do equations part
  if e.isAppOfArity ``Eq 3 then
    let lhs := e.getAppArgs[1]!
    let rhs := e.getAppArgs[2]!
    if lhs != rhs then
      if let (some a, some b) := (lhs.getAppFn.constName?, rhs.getAppFn.constName?) then
        if a != b then IO.println s!"equation\t{a}\t{b}"

set_option maxHeartbeats 0 in
run_cmd do
  let some pin ← IO.getEnv "COMPARATOR" | throwError "missing reference"
  let frozen ← frozenImports pin "scripts/comparator/Challenge.lean" {}
  for mod in frozen do IO.println s!"frozen\t{mod}"
  let env ← getEnv
  for (mod, data) in env.header.moduleNames.zip env.header.moduleData do
    unless (`Structax).isPrefixOf mod do continue
    IO.println s!"module\t{mod}"
    for decl in data.constants do
      if let .inductInfo _ := decl then
        unless isStructure env decl.name do IO.println s!"syntax\t{mod}\t{decl.name}"
      if decl.isTheorem && (`Structax.IR).isPrefixOf mod then
        equations decl.type
        -- The Comparator pins the existing soundness contracts and their
        -- definitions byte-for-byte. New theorems cannot become roots here.
        if frozen.contains mod && decl.name.isStr && decl.name.getString! == "sound" then
          for ref in decl.type.getUsedConstantsAsSet do
            IO.println s!"contract\t{decl.name}\t{ref}"
      if let .defnInfo d := decl then
        for ref in d.value.getUsedConstantsAsSet do
          if let some idx := env.getModuleIdxFor? ref then
            if (`Structax).isPrefixOf env.header.moduleNames[idx]! then
              IO.println s!"uses\t{d.name}\t{ref}"
        if ← Elab.Command.liftCoreM (isAutoDeclOrPrivate_Internal (privateToUserName d.name)) then
          continue
        if isAuxRecursor env d.name || isNoConfusion env d.name ||
            Meta.isMatcherCore env d.name || env.isProjectionFn d.name then continue
        let some result := d.type.getForallBody.getAppFn.constName? | continue
        if result == ``Decidable then continue
        for arg in arguments d.type do
          if let some (.inductInfo _) := env.find? arg then
            if !isStructure env arg && arg != result then
              IO.println s!"consumes\t{mod}\t{d.name}\t{arg}"
