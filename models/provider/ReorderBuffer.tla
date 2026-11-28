---------------------------- MODULE ReorderBuffer ----------------------------
(***************************************************************************)
(* The efa provider's receive reorder buffer, which restores the order of  *)
(* messages from one peer (EFA-MSG-001) on top of a device that delivers   *)
(* them in any order (EFA-MSG-002), as libfabric v2.7.0 does it in         *)
(* efa_rdm_peer_reorder_msg, efa_rdm_pke_proc_rtm_rta,                     *)
(* efa_rdm_peer_proc_pending_items_in_robuf and                            *)
(* efa_rdm_peer_move_overflow_pke_to_recvwin, with ofi_recvwin.h.          *)
(*                                                                         *)
(* The device is the environment: each of the N messages, numbered from S  *)
(* modulo M as the 32-bit msg_id wraps, arrives once, in any order. That   *)
(* is what models/device/SrdDevice.tla allows for single-packet sends.     *)
(*                                                                         *)
(* The receiver keeps exp, the next msg_id it expects. A message that is   *)
(* exp is processed at once; one inside the window [exp, exp + W) waits in *)
(* the window; one past it waits in the overflow list, which is moved into *)
(* the window only when exp becomes a multiple of W. Comparisons are       *)
(* ofi_val32_gt and ofi_val32_inrange: the difference taken modulo M, read *)
(* as signed.                                                              *)
(*                                                                         *)
(* Draining the window is a step of its own, so arrivals may interleave    *)
(* with it, which the provider's single progress thread does not do: the   *)
(* model allows more orders than the code, so what holds here holds there. *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    N,      \* messages from the peer, the k-th with msg_id (S + k) % M
    W,      \* the receive window size (efa_env.recvwin_size, a power of two)
    M,      \* msg_id modulus (2^32 in the code; small here so that ids wrap)
    S       \* the msg_id of the first message

ASSUME W > 0 /\ M >= 4 * W /\ N < (M \div 2) /\ S \in 0..(M - 1)

Msgs == 0..(N - 1)
Id(k) == (S + k) % M

\* ofi_val32_gt and ofi_val32_inrange: the difference modulo M, read as a signed number.
Signed(d) == IF (d % M) < (M \div 2) THEN d % M ELSE (d % M) - M
Gt(x, y) == Signed((x + M) - y) > 0
Ge(x, y) == Signed((x + M) - y) >= 0
Lt(x, y) == Gt(y, x)
InRange(start, len, v) == Ge(v, start) /\ Lt(v, (start + len) % M)

VARIABLES
    arrived,    \* messages the device has delivered
    exp,        \* the msg_id the receiver expects next
    window,     \* msg_ids waiting in the window
    overflow,   \* msg_ids waiting in the overflow list
    delivered,  \* messages handed up, in order
    already     \* a message was taken for one already processed (FI_EFA_ERR_PKT_ALREADY_PROCESSED)

vars == <<arrived, exp, window, overflow, delivered, already>>

Valid(id) == InRange(exp, W, id)
Processed(id) == Gt(exp, id)
MsgOf(id) == CHOOSE k \in Msgs : Id(k) = id

Init ==
    /\ arrived = {}
    /\ exp = S
    /\ window = {}
    /\ overflow = {}
    /\ delivered = <<>>
    /\ already = FALSE

\* After exp moved on to e: at a multiple of W, the overflow entries that now fit go into the window.
Refill(e, ov, win) ==
    IF e % W = 0 THEN [ov |-> {i \in ov : ~InRange(e, W, i)}, win |-> win \cup {i \in ov : InRange(e, W, i)}]
    ELSE [ov |-> ov, win |-> win]

\* The device delivers message k; the receiver processes it, queues it, or sees it as processed already.
Arrive(k) ==
    /\ k \in Msgs \ arrived
    /\ arrived' = arrived \cup {k}
    /\ LET id == Id(k) IN
        IF id = exp THEN
            LET e == (exp + 1) % M
                r == Refill(e, overflow, window)
            IN /\ exp' = e /\ overflow' = r.ov /\ window' = r.win
               /\ delivered' = Append(delivered, k) /\ UNCHANGED already
        ELSE IF ~Valid(id) /\ Processed(id) THEN
            /\ already' = TRUE /\ UNCHANGED <<exp, window, overflow, delivered>>
        ELSE IF Valid(id) THEN
            /\ window' = window \cup {id} /\ UNCHANGED <<exp, overflow, delivered, already>>
        ELSE
            /\ overflow' = overflow \cup {id} /\ UNCHANGED <<exp, window, delivered, already>>

\* The receiver takes the message at the head of the window, which is exp.
Drain ==
    /\ exp \in window
    /\ LET e == (exp + 1) % M
           r == Refill(e, overflow, window \ {exp})
       IN /\ exp' = e /\ overflow' = r.ov /\ window' = r.win
          /\ delivered' = Append(delivered, MsgOf(exp))
    /\ UNCHANGED <<arrived, already>>

Next == (\E k \in Msgs : Arrive(k)) \/ Drain

Spec == Init /\ [][Next]_vars /\ WF_vars(Drain) /\ \A k \in Msgs : WF_vars(Arrive(k))

-----------------------------------------------------------------------------
TypeOK ==
    /\ arrived \subseteq Msgs
    /\ exp \in 0..(M - 1)
    /\ Cardinality(window) <= W
    /\ already \in BOOLEAN

\* EFA-MSG-001: messages are handed up in the order they were sent, each once.
EFA_MSG_001 == \A i \in DOMAIN delivered : delivered[i] = i - 1

\* A message the device delivered once is never taken for one already processed.
NeverAlready == ~already

\* Every message is handed up in the end: nothing waits forever in the window or the overflow list.
AllDelivered == <>(Len(delivered) = N)
=============================================================================
