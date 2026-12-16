"""The planner: from queries and rules to a program.

    structure   split queries into static structure and array slots
    search      build the graph of goals and of the rules that could meet them
    compile     drive exact preconditioner trials and diagnostic alternative checks
    extract     choose one rule per goal so that the whole plan is cheapest
    assemble    join the chosen rules' instructions into one program
    replay      trace the rules of a saved plan again and compare their instructions
    verification  rank final programs for an explicitly requested checker
    pullback    plan the cotangent of a plan with the same machinery
    report      explain the finished plan and its cost
    diagnose    explain why there is no plan

The runtime dependency graph is acyclic. Search supplies its expansion callback
to the trial compiler, which consumes extraction and assembly. Those lower layers
raise structured failures; the front end asks diagnostics to explain them.

Planning reads structure only. There are two kinds of goal: answer this kind of query
on this operator, and give this operator in this form. A goal is met by a rule whose own
goals are met, on the operator as written or on a rewrite of it. Search finds every way
within the budget; extraction then picks one way per goal for the plan as a whole, so
that a factorization serving three queries is paid for once and is preferred to three
cheaper ones.
"""
