--------------------------- MODULE SrdDeviceTrace ---------------------------
(***************************************************************************)
(* Trace validation: is what the device stand-in did a behaviour of        *)
(* SrdDevice? Trace is the stand-in's trace of one sender QP and one       *)
(* receiver QP, operations renumbered 1..N in the order they were posted.  *)
(* Each step must be the model action the event names, taken from the      *)
(* state the earlier events led to. If an event is not allowed there, no   *)
(* behaviour reaches the end of the trace, and NotDone is never violated.  *)
(* tools/trace_check.py writes the constants and reads the verdict.        *)
(***************************************************************************)
EXTENDS SrdDevice

CONSTANT Trace

VARIABLE i

TVars == <<vars, i>>

TInit == Init /\ i = 1

TNext ==
    /\ i <= Len(Trace)
    /\ LET e == Trace[i] IN
        \/ e.a = "post" /\ e.o = posted + 1 /\ Post
        \/ e.a = "place" /\ Place(<<e.o, e.k>>)
        \/ e.a = "match" /\ Match(e.o)
        \/ e.a = "ack" /\ Ack(e.o)
        \/ e.a = "tx" /\ TxComplete(e.o)
        \/ e.a = "rx" /\ RxComplete(e.o)
    /\ i' = i + 1

TSpec == TInit /\ [][TNext]_TVars

\* Violated exactly when the whole trace was replayed: the verdict "accepted".
NotDone == i <= Len(Trace)

\* How far a rejected trace got: TLC reports the largest i it reached.
=============================================================================
