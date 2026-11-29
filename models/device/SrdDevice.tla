------------------------------ MODULE SrdDevice ------------------------------
(***************************************************************************)
(* The SRD device as a provider sees it through verbs, for the guarantees  *)
(* in spec/efa.toml whose layer is "device". One sender QP posts sends and *)
(* RDMA writes to one receiver QP. A write travels as several packets, and *)
(* may carry immediate data that raises a completion at the target.        *)
(*                                                                         *)
(* What the device is allowed to do is the next-state relation: it places  *)
(* any packet on the wire next (SRD keeps no order), places each packet    *)
(* once, acknowledges an operation to the sender only after the target    *)
(* took the whole of it in, gives the sender a transmit completion only    *)
(* after that acknowledgement, and raises a write's remote completion only *)
(* after all of its data is placed.                                        *)
(*                                                                         *)
(* Each operator named after a record (EFA_RMA_002 for EFA-RMA-002) checks *)
(* that record. For a "forbids" record it is an invariant that must hold.  *)
(* For a "permits" record, Witness_<id> is an invariant that must be       *)
(* violated: its counterexample is a run in which the permitted behaviour  *)
(* happens, which shows the model does not forbid it.                      *)
(*                                                                         *)
(* Not modelled: the data inside a packet (EFA-RMA-004 to 007 are about    *)
(* 128-byte blocks within one), memory registration and access, errors.    *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    N,          \* operations 1..N, posted in that order
    Kind,       \* Kind[o] \in {"send", "write"}
    Packets,    \* Packets[o]: how many packets operation o travels as
    Imm         \* Imm[o]: a write carrying immediate data

Ops == 1..N

VARIABLES
    posted,     \* operations 1..posted have been posted
    before,     \* before[o]: operations whose transmit completion the sender had when it posted o
    wire,       \* packets <<o, k>> posted and not yet placed
    order,      \* packets in the order the target placed them
    matched,    \* sends, in the order the target matched them to receives
    acked,      \* operations the target acknowledged to the sender
    txdone,     \* operations with a transmit completion at the sender
    rxdone      \* writes with immediate data whose completion the target raised

vars == <<posted, before, wire, order, matched, acked, txdone, rxdone>>

Pkts(o) == {<<o, k>> : k \in 1..Packets[o]}
Range(s) == {s[i] : i \in DOMAIN s}
Placed == Range(order)
AllPlaced(o) == Pkts(o) \subseteq Placed
\* The position at which packet p was placed.
At(p) == CHOOSE i \in DOMAIN order : order[i] = p

Init ==
    /\ posted = 0
    /\ before = [o \in Ops |-> {}]
    /\ wire = {}
    /\ order = <<>>
    /\ matched = <<>>
    /\ acked = {}
    /\ txdone = {}
    /\ rxdone = {}

\* The sender posts the next operation; what it has seen complete so far is recorded with it.
Post ==
    /\ posted < N
    /\ LET o == posted + 1 IN
        /\ posted' = o
        /\ before' = [before EXCEPT ![o] = txdone]
        /\ wire' = wire \cup Pkts(o)
    /\ UNCHANGED <<order, matched, acked, txdone, rxdone>>

\* The device places any packet on the wire: SRD keeps no order between packets or operations.
Place(p) ==
    /\ p \in wire
    /\ wire' = wire \ {p}
    /\ order' = Append(order, p)
    /\ UNCHANGED <<posted, before, matched, acked, txdone, rxdone>>

\* The target matches a send whose data has all arrived to the next posted receive.
Match(o) ==
    /\ o \in 1..posted
    /\ Kind[o] = "send"
    /\ AllPlaced(o)
    /\ o \notin Range(matched)
    /\ matched' = Append(matched, o)
    /\ UNCHANGED <<posted, before, wire, order, acked, txdone, rxdone>>

\* The target acknowledges an operation once it took the whole of it in.
Ack(o) ==
    /\ o \in 1..posted
    /\ o \notin acked
    /\ AllPlaced(o)
    /\ Kind[o] = "send" => o \in Range(matched)
    /\ acked' = acked \cup {o}
    /\ UNCHANGED <<posted, before, wire, order, matched, txdone, rxdone>>

\* The sender's transmit completion comes after the target's acknowledgement.
TxComplete(o) ==
    /\ o \in acked
    /\ o \notin txdone
    /\ txdone' = txdone \cup {o}
    /\ UNCHANGED <<posted, before, wire, order, matched, acked, rxdone>>

\* A write with immediate data raises its completion at the target once all of its data is placed.
RxComplete(o) ==
    /\ o \in 1..posted
    /\ Kind[o] = "write" /\ Imm[o]
    /\ AllPlaced(o)
    /\ o \notin rxdone
    /\ rxdone' = rxdone \cup {o}
    /\ UNCHANGED <<posted, before, wire, order, matched, acked, txdone>>

Next ==
    \/ Post
    \/ \E p \in wire : Place(p)
    \/ \E o \in Ops : Match(o) \/ Ack(o) \/ TxComplete(o) \/ RxComplete(o)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Invariants of the model itself. *)

TypeOK ==
    /\ posted \in 0..N
    /\ wire \subseteq UNION {Pkts(o) : o \in Ops}
    /\ acked \subseteq Ops /\ txdone \subseteq acked /\ rxdone \subseteq Ops

\* The target acknowledges only what it took the whole of in.
AckAfterPlaced == \A o \in acked : AllPlaced(o)

\* Each packet is placed at most once, and never while it is still on the wire.
PlacedOnce ==
    /\ Len(order) = Cardinality(Placed)
    /\ wire \cap Placed = {}

-----------------------------------------------------------------------------
(* "forbids" records: invariants that must hold. *)

\* EFA-RMA-002: an operation posted after another's transmit completion does not land before it.
EFA_RMA_002 ==
    \A o \in 1..posted, q \in Ops :
        q \in before[o] => \A p \in Pkts(o) : p \in Placed => (AllPlaced(q) /\ \A r \in Pkts(q) : At(r) < At(p))

\* EFA-CQD-001: a write's remote completion with immediate data comes after all of its data has landed.
EFA_CQD_001 == \A o \in rxdone : AllPlaced(o)

-----------------------------------------------------------------------------
(* "permits" records: Witness_<id> says the behaviour never happens; TLC must find it does. *)

\* EFA-MSG-002: sends may be matched in an order other than the one they were posted in.
Witness_EFA_MSG_002 == \A i, j \in DOMAIN matched : i < j => matched[i] < matched[j]

\* EFA-RMA-001: of two writes, the second posted before the first one's transmit completion, the second
\* may take effect first: all of its data lands before any of the first's.
Witness_EFA_RMA_001 ==
    ~ \E o, q \in 1..posted :
        /\ o < q /\ Kind[o] = "write" /\ Kind[q] = "write" /\ o \notin before[q]
        /\ AllPlaced(o) /\ AllPlaced(q)
        /\ \A a \in Pkts(o), b \in Pkts(q) : At(b) < At(a)
=============================================================================
