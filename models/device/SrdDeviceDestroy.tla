------------------------- MODULE SrdDeviceDestroy -------------------------
(***************************************************************************)
(* SrdDevice plus the one promise that model has no action for: what        *)
(* happens to a sender's operations when its queue pair is destroyed. PR    *)
(* #104 and the runtime contract monitor of PR #112 (tools/device_monitor.py,*)
(* tests/device/destroy_queued.c) establish it in C; this module states it  *)
(* as a safety invariant over SrdDevice's own vocabulary and lets TLC check  *)
(* it against every interleaving of the destroy with the posting, placing   *)
(* and acking SrdDevice already models that this module's one atomic        *)
(* Destroy step allows -- that the step itself is atomic is taken from the  *)
(* C argument in the next paragraph, not independently checked here.        *)
(*                                                                           *)
(* Every call to complete_op, op_end, free_op or inflight_take in src/device/ is inside exactly four           *)
(* functions: pump_op, tx_forget_qp and handle(), always under ctx->lock, and sd_agent_stop, which is not       *)
(* (see below for why that one is still sound). None of complete_op, op_end, free_op, inflight_take or pump_op  *)
(* itself takes or releases a lock of its own (checked directly, reading each body, not inferred from their     *)
(* callers). pump_op and handle() are each reached from two places: ibv_destroy_qp (qp.c) holds ctx->lock for   *)
(* the whole of tx_forget_qp (agent.c), which calls both directly under that same call; and agent_main's        *)
(* receive-and-retry loop (agent.c) holds the lock across calling handle() for each frame and pump() (which     *)
(* itself only calls pump_op) once per pass. tx_forget_qp's own retry loop, over an operation still in the      *)
(* agent's own queue, can run for up to SD_ORPHAN_SEND_MS, 2 s, as a plain usleep(50) poll -- not                *)
(* pthread_cond_wait or pthread_cond_timedwait, which release a mutex while they block -- so it never gives the *)
(* lock up either. The post path (sd_wr_complete, qp.c) also takes ctx->lock, to append a newly posted          *)
(* operation onto the agent's own queue under the same lock as everything above, but it never itself calls      *)
(* complete_op, op_end, free_op or inflight_take: pumping that operation, and completing it if pumping fails,   *)
(* happens later, from pump() inside agent_main's own locked loop. sd_agent_stop's own operation-ending loop    *)
(* (agent.c, "context closed") runs without ctx->lock held: pthread_join only guarantees the agent thread       *)
(* itself has stopped, not that no application thread is still calling ibv_destroy_qp or posting on some other  *)
(* queue pair of the same context concurrently. That loop is sound only because closing the whole context       *)
(* while another thread still uses it is already a caller error with no promised behaviour, the same as using   *)
(* any other object after it is freed; it is a different event, the device's own lifetime ending, not a        *)
(* single queue pair's destroy while the context and its other queue pairs stay alive, which is all this        *)
(* module's Destroy and EFA-QPD-001 are about. ibv_dereg_mr (device.c) takes ctx->lock too, but never calls any  *)
(* of complete_op, op_end, free_op or inflight_take, so memory region deregistration ends no operation directly *)
(* either way. So no other thread ever reads tx_forget_qp's retry-loop state or acts on this queue pair again    *)
(* while the context stays alive. tx_forget_qp's own call has two phases, not one: it first drains frames       *)
(* already queued on this queue pair's own socket through handle() -- which, for an SD_F_ACK or SD_F_READ_RESP, *)
(* completes the operation the ordinary way, the same as if no destroy were happening, removing it from         *)
(* ag->inflight via inflight_take (a take-once splice out of that list) and pushing a real completion, not an   *)
(* orphaned one -- strictly before its own later sweep, which force-ends every remaining entry belonging to     *)
(* this queue pair (not to the context's other queue pairs, which the sweep leaves alone -- ag->tx's own guard  *)
(* compares x->from to qp, ag->inflight's compares the entry's own qp field to qp) in ag->tx and ag->inflight   *)
(* as "qp destroyed [before it was sent]", and only at that point sets qp to "gone". An operation the drain     *)
(* already completed is gone from the list by the time the sweep runs, in the same single-threaded call, so    *)
(* the two phases can never both act on it. tx_forget_qp's own retry loop, over what pump_op could not yet get *)
(* onto the wire, is the direct call from tx_forget_qp already named above, not a third place pump_op is       *)
(* reached from -- but it is still worth spelling out, because it is not a third outcome kind either: the      *)
(* loop sets x->op->orphaned = true before every call to pump_op, so any failure pump_op would otherwise report *)
(* through complete_op's ordinary path (an invalid address handle, a bad length, an invalid local key, or       *)
(* send_frame itself failing) instead takes complete_op's orphaned branch, which never pushes a completion and  *)
(* always logs the same "dropped"/"qp destroyed" record the sweep's own drops use, regardless of which check    *)
(* actually failed. A send that does get onto the wire is not completed by pump_op either way: it is added      *)
(* to ag->inflight and left there for the ag->inflight sweep above, after the retry loop sets x->op to NULL so  *)
(* the ag->tx sweep below does not also try to end it. Every path through this retry loop therefore still ends  *)
(* in one of this module's two existing records, never a normal completion and always the destroy's own; there  *)
(* is no third outcome for Terminal(o) to name. In this module, the drain's ordinary completions are TxCompleteD *)
(* steps like any other, free to interleave with everything else while qp = "live"; Destroy below is the sweep  *)
(* alone, the one step that takes qp to "gone" and moves whatever is still pending at that point straight to    *)
(* txerr. Destroy is enabled in every state where qp = "live"; TxCompleteD(o) is enabled in every such state    *)
(* where o is additionally pending and TxComplete's own guard holds -- so once some operation is both posted    *)
(* and eligible to complete, a run with some number of TxCompleteD steps immediately followed by one Destroy,   *)
(* the drain's own completions followed by the sweep, is already one of the interleavings NextD allows and TLC *)
(* explores; no new action is needed for it. The one race this would                                           *)
(* otherwise leave open -- an acknowledgement completing an operation at the same moment a destroy ends it --   *)
(* has two parts. Another thread never runs that acknowledgement concurrently with this call, because ctx->lock *)
(* excludes it, as above. And tx_forget_qp's own drain-before-sweep order, together with inflight_take's        *)
(* take-once removal, excludes its own two phases from racing each other. Both parts together are what makes    *)
(* the sweep atomic with respect to everything else, not the lock by itself. tools/device_monitor.py's          *)
(* destroy_queued workload does not exercise either part of that argument: its peer is SIGSTOPed before the     *)
(* sender posts anything and is not SIGCONTed until after the queue pair is destroyed, so the drain never has   *)
(* anything queued to complete and no acknowledgement for this queue pair is ever in flight, on another thread  *)
(* or already queued on its socket, for a destroy to race against; no test exercises this race, and the         *)
(* reasoning above is what excludes it instead.                                                                  *)
(*                                                                           *)
(* RecordDestroyedOps names PR #104's fix. It is coarser than the bug PR #104 describes, which was specific to *)
(* operations still queued at the agent (not yet handed to pump_op): since Post places an operation's packets *)
(* on the wire in the same step it posts them, this model has no "queued but not yet on the wire" state to     *)
(* single out, so the mutation below drops every operation Destroy meets, a superset of that bug rather than a *)
(* reproduction of its exact shape.                                         *)
(*                                                                           *)
(* Not modelled: a destroy that is not reached, or that never returns (liveness) -- see NoSilentDrop's own     *)
(* comment, and the still-open distribution-row efa-fabric stall this takes no position on either way. Also   *)
(* not modelled: the race this module's two-phase argument sets aside by construction, an acknowledgement      *)
(* completing an operation at the same moment a destroy ends it -- see the paragraph above arguing that the     *)
(* lock together with tx_forget_qp's own drain-before-sweep order, not the lock alone and not this model or    *)
(* the runtime monitor, is what rules that race out; the two different reason strings a dropped operation's    *)
(* event carries ("qp destroyed" once sent, "qp destroyed before it was sent" otherwise), which do not change   *)
(* which set an operation ends up in; that an operation's packets already on the wire when                     *)
(* txerr records it can still be placed, matched, acked and reach RxComplete afterwards (Destroy leaves `wire` *)
(* untouched on purpose: tx_forget_qp still lets what is already on the wire land, it only stops owing the     *)
(* sender a completion for it); memory region deregistration (EFA-MRA-001/002, a different real-hardware       *)
(* guarantee about MR abort on a live connection); and more than one queue pair, since this model has only     *)
(* one sender qp -- that a destroy leaves every other queue pair's own operations alone is true in the C (the   *)
(* sweep's own guards: x->from compared to qp on ag->tx, the entry's own qp field compared to qp on             *)
(* ag->inflight), but unchecked by this model, which cannot pose the question with one qp.                     *)
(* Also not modelled: whether tools/device_monitor.py's own rule that nothing completes at a destroyed queue    *)
(* pair after its destroy event (its check()'s "how == completed" branch) is consistent with the drain's own   *)
(* ordinary completions above. dev_event emits the "destroy" marker at entry into tx_forget_qp, before the     *)
(* drain runs -- this module's own Destroy, by contrast, is the sweep alone, the point after the drain where    *)
(* qp actually becomes "gone" -- so a drain that completes an operation would log that completion after the     *)
(* destroy marker, for the same queue pair, exactly what that rule rejects. No existing workload exercises      *)
(* this: destroy_queued.c's peer is SIGSTOPed before anything is posted, so its drain always finds nothing      *)
(* queued. Whether a real drain-time completion is possible in practice, and whether the monitor's rule is      *)
(* right to reject it if so, is an open question this change does not resolve (Issue #117) -- unlike Issue #81, *)
(* this one needs no real hardware, since both the drain and the destroy marker it is compared against are      *)
(* this stand-in's own code.                                                                                     *)
(***************************************************************************)
EXTENDS SrdDevice

VARIABLES
    qp,         \* the sender's queue pair: "live" or "gone"
    pending,    \* operations posted on qp that have not yet reached a terminal record
    txerr       \* operations that ended in the destroy's error record ("qp destroyed[ before it was sent]")

dvars == <<qp, pending, txerr>>

\* An operation has reached a terminal record: a normal completion, or the destroy's error record.
Terminal(o) == o \in txdone \/ o \in txerr

InitD == Init /\ qp = "live" /\ pending = {} /\ txerr = {}

\* Posting adds the new operation to what the device still owes a terminal record.
PostD ==
    /\ qp = "live"
    /\ Post
    /\ pending' = pending \cup {posted'}
    /\ UNCHANGED <<qp, txerr>>

\* A normal completion clears its operation from pending once it has a terminal record. Flipped to FALSE, an
\* operation stays in pending after it completes, so it reads as both pending and terminal at once the moment
\* TxCompleteD fires, while qp is still "live" -- Accounted catches this immediately. This is a "both" bug, not
\* a "neither" one, so NoSilentDrop never catches it at all: the operation is already Terminal (TxComplete put
\* it in txdone), and stays Terminal even if a later Destroy also sweeps it into txerr -- that double record is
\* what makes OneTerminal fail instead, a different, later-firing symptom of the same root cause. ci/models.sh
\* checks this mutation against both Accounted and OneTerminal, each alone; that NoSilentDrop holds throughout
\* it is confirmed by hand, not asserted by ci/models.sh, which only ever checks that a mutation is caught,
\* never that an unrelated invariant keeps holding under it. By hand: with this line flipped to FALSE, TLC
\* -config a copy of destroy.cfg with only "INVARIANT NoSilentDrop" against MC_SrdDeviceDestroy reports "Model
\* checking completed. No error has been found." over the same state space destroy.cfg itself explores. A
\* plain TRUE/FALSE constant, as RecordDestroyedOps below, so the mutation needs no more than a word swap.
ClearsPendingOnComplete == TRUE

\* An operation posted on a live queue pair completes normally. This covers an ordinary acknowledgement
\* unrelated to any destroy, and also the ordinary completions a later destroy's own drain produces for frames
\* already queued on the socket (see this module's header): either way, it happens while qp = "live", strictly
\* before the Destroy below, which is the point tx_forget_qp's sweep -- not the drain -- commits to ending
\* whatever is left.
TxCompleteD(o) ==
    /\ qp = "live"
    /\ o \in pending
    /\ TxComplete(o)
    /\ pending' = IF ClearsPendingOnComplete THEN pending \ {o} ELSE pending
    /\ UNCHANGED <<qp, txerr>>

\* PR #104: a destroy that meets a still-posted operation records it, instead of letting it vanish. Flipped to
\* FALSE, every operation Destroy meets is dropped with no record (NoSilentDrop then fails): a superset of
\* PR #104's bug, which was specific to operations still queued at the agent -- see this module's header. A
\* plain TRUE/FALSE constant rather than a change to Destroy's own formula, so the mutation needs no more than
\* a word swap.
RecordDestroyedOps == TRUE

\* The queue pair is destroyed: the sweep inside tx_forget_qp, the point qp becomes "gone", not entry into
\* ibv_destroy_qp or tx_forget_qp as a whole (the drain that runs first is ordinary TxCompleteD steps, above).
\* This one step does not return until every operation it still owed a record has one (this module's header has
\* the full argument for why nothing else can act in between). Nothing stays pending afterwards.
Destroy ==
    /\ qp = "live"
    /\ qp' = "gone"
    /\ txerr' = txerr \cup (IF RecordDestroyedOps THEN pending ELSE {})
    /\ pending' = {}
    /\ UNCHANGED vars

NextD ==
    \/ PostD \/ Destroy
    \/ \E o \in Ops : TxCompleteD(o)
    \/ /\ \/ \E p \in wire : Place(p)
          \/ \E o \in Ops : Match(o) \/ Ack(o) \/ RxComplete(o)
       /\ UNCHANGED dvars

SpecD == InitD /\ [][NextD]_<<vars, dvars>>

-----------------------------------------------------------------------------
(* Invariants of the model itself. *)

TypeOKD ==
    /\ qp \in {"live", "gone"}
    /\ pending \subseteq Ops
    /\ txerr \subseteq Ops

-----------------------------------------------------------------------------
(* The promise PR #104 fixed and PR #112 monitors at runtime, stated using EFA-QPD-001's own "never both and *)
(* never neither" (spec/efa.toml): NoSilentDrop is never neither, OneTerminal is never both; Accounted is the *)
(* per-state bookkeeping (pending xor terminal) that catches either kind at the first state it goes wrong. *)

\* Never neither: once the destroy has finished, every operation ever posted has a terminal record. This is a
\* safety property, not the liveness claim that a destroy always finishes (NextD never requires Destroy to be
\* taken; a run that keeps choosing other actions forever simply never reaches qp = "gone", and this invariant
\* holds vacuously of it). Whether a destroy is guaranteed to finish is exactly the still-open question for the
\* distribution row's efa-fabric stall (docs/emulation.md, Issue #114); this module takes no position on it.
NoSilentDrop == qp = "gone" => \A o \in 1..posted : Terminal(o)

\* Pending xor terminal, at every state rather than only once qp = "gone": an operation is never both pending
\* and terminal, and never neither, at all times. Together with pending = {} at "gone" (true by Destroy's own
\* definition) this implies NoSilentDrop; on its own it does not rule out an operation counted in both txdone
\* and txerr (that is OneTerminal's job). Its value over NoSilentDrop is catching a violation the instant it
\* first happens rather than only once qp = "gone": see ClearsPendingOnComplete's own mutation, a "both" bug
\* that Accounted catches immediately and that NoSilentDrop never catches at all, because the operation is
\* already Terminal from the moment it wrongly stays in pending, and remains so even once a later Destroy also
\* sweeps it into txerr (that makes OneTerminal fail instead, not NoSilentDrop).
Accounted == \A o \in 1..posted : (o \in pending) # Terminal(o)

\* Never both, the fact Accounted does not by itself rule out, restated on txdone/txerr directly, because
\* EFA-QPD-001's checked_by cites this by name: an operation is never both normally completed and recorded as
\* the destroy's error. Independent of Accounted: its own mutation on Destroy's formula (in ci/models.sh, not
\* on RecordDestroyedOps or ClearsPendingOnComplete) passes both NoSilentDrop and Accounted -- ci/models.sh
\* only asserts that OneTerminal itself is caught, so this is confirmed by hand too, the same way as
\* ClearsPendingOnComplete's own comment: checking that one mutation with "INVARIANT NoSilentDrop" and with
\* "INVARIANT Accounted" in turn, both report no error. OneTerminal also shares ClearsPendingOnComplete's
\* mutation with Accounted (each checked alone, per mutate()'s own design), since a normal completion left
\* stuck in pending is also swept into txerr by the next destroy, double recording it; that is Accounted's
\* fault line too, not an independent one.
OneTerminal == txdone \cap txerr = {}

-----------------------------------------------------------------------------
(* A reachability check, not a record in spec/efa.toml: the model must be able to take both outcomes an      *)
(* operation can have in the same run, or NoSilentDrop/OneTerminal would hold only because one of them is    *)
(* never explored. TxCompleteD only ever fires while qp = "live", strictly before the Destroy step (the sweep) *)
(* that follows it, so txdone # {} at qp = "gone" means some operation reached a normal completion -- whether  *)
(* unrelated to any destroy or produced by this very destroy's own drain, TxCompleteD does not distinguish --  *)
(* and txerr # {} means the sweep also had something left to record -- two genuinely different histories, not *)
(* one relabelled.                                                                                              *)
Witness_DestroyBothOutcomes == ~(qp = "gone" /\ txdone # {} /\ txerr # {})

=============================================================================
