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
def arguments (type : Expr) : MetaM (Array Name) :=
  Meta.forallTelescope type fun xs _ => do
    let mut heads := #[]
    for x in xs do
      let dom ← Meta.withReducible <| Meta.whnf (← Meta.inferType x)
      if let some name := dom.getAppFn.constName? then heads := heads.push name
    return heads

-- Library operations such as OfNat.ofNat are not replay definitions.
def coreDefinition (env : Environment) (name : Name) : Bool := Id.run do
  let some idx := env.getModuleIdxFor? name | return false
  return (`Structax.IR).isPrefixOf env.header.moduleNames[idx]! &&
    (env.find? name).any (·.isDefinition)

-- Only unconditional equations establish a bridge. Reject the whole subtree
-- under a proof binder, including hidden propositions and vacuous assumptions.
partial def equations (type : Expr) : MetaM Unit :=
  Meta.forallTelescope type fun xs e => do
    for x in xs do
      let dom ← Meta.whnf (← Meta.inferType x)
      if ← Meta.isProp dom then return
    if e.isAppOfArity ``And 2 then
      for part in e.getAppArgs do equations part
    if e.isAppOfArity ``Eq 3 then
      let lhs := e.getAppArgs[1]!
      let rhs := e.getAppArgs[2]!
      if lhs != rhs then
        if let (some a, some b) := (lhs.getAppFn.constName?, rhs.getAppFn.constName?) then
          let env ← getEnv
          if a != b && coreDefinition env a && coreDefinition env b then
            IO.println s!"equation\t{a}\t{b}"

-- Only result heads contribute to replay. A scrutinee, condition or argument
-- may be discarded. One unknown result branch invalidates the entire definition.
partial def resultHeads (value : Expr) : MetaM (Option (Array Name)) :=
  Meta.lambdaTelescope value.consumeMData fun _ body => do
    let e := body.consumeMData
    let branches ← if let some matcher ← Meta.matchMatcherApp? e then
      pure matcher.alts
    else if e.isAppOfArity ``ite 5 || e.isAppOfArity ``dite 5 then
      pure (e.getAppArgs.extract 3 5)
    else
      return e.getAppFn.consumeMData.constName?.map fun name => #[name]
    let mut heads := #[]
    for branch in branches do
      let some names ← resultHeads branch | return none
      heads := heads ++ names
    return some heads

set_option maxHeartbeats 0 in
run_cmd Elab.Command.liftTermElabM do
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
        -- Compiler-generated equations describe only one pattern at a time.
        unless ← Meta.isEqnThm decl.name do equations decl.type
        -- The Comparator pins the existing soundness contracts and their
        -- definitions byte-for-byte. New theorems cannot become roots here.
        if frozen.contains mod && decl.name.isStr && decl.name.getString! == "sound" then
          for ref in decl.type.getUsedConstantsAsSet do
            IO.println s!"contract\t{decl.name}\t{ref}"
      if let .defnInfo d := decl then
        -- Discard unused arguments and lets before drawing dependency edges.
        let value ← Core.betaReduce (← Meta.zetaReduce d.value)
        -- Full dependency traversal is reserved for the immutable soundness
        -- contracts. New definitions can only connect through result heads.
        if frozen.contains mod then
          for ref in value.getUsedConstantsAsSet do
            if let some idx := env.getModuleIdxFor? ref then
              if frozen.contains env.header.moduleNames[idx]! then
                IO.println s!"contract_dep\t{d.name}\t{ref}"
        if (`Structax.IR).isPrefixOf mod then
          if let some heads ← resultHeads value then
            for head in heads do IO.println s!"head\t{d.name}\t{head}"
        if ← isAutoDeclOrPrivate_Internal (privateToUserName d.name) then
          continue
        if isAuxRecursor env d.name || isNoConfusion env d.name ||
            Meta.isMatcherCore env d.name || env.isProjectionFn d.name then continue
        let some result := d.type.getForallBody.getAppFn.constName? | continue
        if result == ``Decidable then continue
        for arg in ← arguments d.type do
          if let some (.inductInfo _) := env.find? arg then
            if !isStructure env arg && arg != result then
              IO.println s!"consumes\t{mod}\t{d.name}\t{arg}"
