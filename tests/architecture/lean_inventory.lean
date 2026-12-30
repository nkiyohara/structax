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

-- Value-container aliases (`Env`, `Val`, `Matrix`) are NOT functions consuming syntax.
def isContainerHead (e : Expr) : Bool :=
  match e.getAppFn.constName? with
  | some `Structax.IR.Env | some `Structax.IR.Val | some `Matrix => true
  | _ => false

-- Peel function binders and unfold both `abbrev` and plain `def` type aliases
-- (full transparency), stopping at value-container aliases.
partial def nonEnvTelescope (type : Expr) (k : Array Expr → Expr → MetaM α) : MetaM α :=
  go #[] type
where
  go (xs : Array Expr) (e : Expr) : MetaM α := do
    match e.consumeMData with
    | .forallE name dom body bi =>
      Meta.withLocalDecl name bi dom fun x =>
        go (xs.push x) (body.instantiate1 x)
    | e =>
      if isContainerHead e then
        k xs e
      else
        let e' ← Meta.withTransparency .all <| Meta.whnf e
        if e' != e && e'.isForall then go xs e' else k xs e'

-- Collect consumed types separately from types merely constructed or mentioned
-- in a proof. Neither the definition nor its argument needs a conventional name.
def arguments (type : Expr) : MetaM (Array Name) :=
  nonEnvTelescope type fun xs _ => do
    let mut heads := #[]
    for x in xs do
      let dom0 ← Meta.inferType x
      let dom ←
        if isContainerHead dom0 then pure dom0 else Meta.withTransparency .all <| Meta.whnf dom0
      if let some name := dom.getAppFn.constName? then heads := heads.push name
    return heads

-- Library operations such as OfNat.ofNat are not replay definitions.
def coreDefinition (env : Environment) (name : Name) : Bool := Id.run do
  let some idx := env.getModuleIdxFor? name | return false
  return (`Structax.IR).isPrefixOf env.header.moduleNames[idx]! &&
    (env.find? name).any (·.isDefinition)

-- Require every argument of the certified head `a` to be a distinct universally
-- quantified binder from `outerFVars`, preventing partial/constructor-specialized
-- theorems (e.g. `propPartial (.lit 0) ... ↔ env = p.run ρ`) from bridging all branches.
def allDistinctFVars (outerFVars : Array Expr) (app : Expr) : Bool := Id.run do
  let mut seen : Array FVarId := #[]
  for arg in app.getAppArgs do
    let a := arg.eta
    unless a.isFVar && outerFVars.contains a do return false
    let id := a.fvarId!
    if seen.contains id then return false
    seen := seen.push id
  return true

-- Check whether `other` is an equality `v = b ...` (or `b ... = v`) where `v` is
-- a universally quantified non-Prop binder appearing in `pred` and not inside `b ...`,
-- and `b` is a core definition distinct from `a`.
def relationalTarget (env : Environment) (outerFVars : Array Expr) (a : Name)
    (pred other : Expr) : Option Name := do
  guard (other.isAppOfArity ``Eq 3)
  let u := other.getAppArgs[1]!.eta
  let v := other.getAppArgs[2]!.eta
  guard (u != v)
  let checkPair (var term : Expr) : Option Name := do
    guard (var.isFVar && outerFVars.contains var)
    guard (pred.containsFVar var.fvarId! && !term.containsFVar var.fvarId!)
    let b ← term.getAppFn.constName?
    guard (a != b && coreDefinition env b)
    return b
  checkPair u v <|> checkPair v u

-- Reject propositional hypotheses and uninhabited Type hypotheses (`Empty`,
-- `PEmpty`, custom 0-constructor inductives, or products carrying one).
partial def isVacuousDom (env : Environment) (dom : Expr) : MetaM Bool := do
  let dom ← Meta.withTransparency .all <| Meta.whnf dom
  if ← Meta.isProp dom then return true
  let some name := dom.getAppFn.constName? | return false
  if let some (.inductInfo info) := env.find? name then
    if info.ctors.isEmpty then return true
  if name == ``Prod || name == ``PProd then
    for arg in dom.getAppArgs do
      if ← isVacuousDom env arg then return true
  return false

def usesEmptyElim (env : Environment) (val : Expr) : Bool :=
  val.getUsedConstantsAsSet.any fun c =>
    match c with
    | .str parent suf =>
      if suf == "rec" || suf == "casesOn" || suf == "elim" then
        match env.find? parent with
        | some (.inductInfo info) => info.ctors.isEmpty
        | _ => false
      else false
    | _ => false

-- Only unconditional equations (or unconditional relational `Iff` graphs) whose
-- certified head is applied to distinct universally-quantified binders establish
-- a directed bridge `equation\t<certified>\t<backing>`.
partial def equations (type : Expr) (val? : Option Expr := none) : MetaM Unit := do
  let env ← getEnv
  if let some v := val? then
    if usesEmptyElim env v then return
  Meta.withTransparency .all <| Meta.forallTelescopeReducing type fun xs e => do
    for x in xs do
      if ← isVacuousDom env (← Meta.inferType x) then return
    if e.isAppOfArity ``And 2 then
      for part in e.getAppArgs do equations part
    if e.isAppOfArity ``Eq 3 then
      let lhs := e.getAppArgs[1]!
      let rhs := e.getAppArgs[2]!
      if lhs != rhs then
        if let (some a, some b) := (lhs.getAppFn.constName?, rhs.getAppFn.constName?) then
          if a != b && coreDefinition env a && coreDefinition env b then
            if allDistinctFVars xs lhs then IO.println s!"equation\t{a}\t{b}"
            if allDistinctFVars xs rhs then IO.println s!"equation\t{b}\t{a}"
    if e.isAppOfArity ``Iff 2 then
      let lhs := e.getAppArgs[0]!
      let rhs := e.getAppArgs[1]!
      if lhs != rhs then
        for (pred, other) in #[(lhs, rhs), (rhs, lhs)] do
          if let some a := pred.getAppFn.constName? then
            if coreDefinition env a && allDistinctFVars xs pred then
              if let some b := relationalTarget env xs a pred other then
                IO.println s!"equation\t{a}\t{b}"
              else if let some b := other.getAppFn.constName? then
                if a != b && coreDefinition env b then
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
      if let .thmInfo ti := decl then
        if (`Structax.IR).isPrefixOf mod then
          -- Compiler-generated equations describe only one pattern at a time.
          unless ← Meta.isEqnThm decl.name do equations ti.type (some ti.value)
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
        -- Audit both data-returning and Prop-valued definitions (including
        -- reducible Prop and function-type aliases) so relational semantics
        -- cannot escape detection.
        let (isPropBody, result?) ← nonEnvTelescope d.type fun _ body => do
          let body ←
            if isContainerHead body then pure body else Meta.withTransparency .all <| Meta.whnf body
          return (body == .sort .zero, body.getAppFn.constName?)
        if !isPropBody && result?.isNone then continue
        if result? == some ``Decidable then continue
        for arg in ← arguments d.type do
          if let some (.inductInfo _) := env.find? arg then
            if !isStructure env arg && result? != some arg then
              IO.println s!"consumes\t{mod}\t{d.name}\t{arg}"
