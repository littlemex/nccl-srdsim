------------------------ MODULE MC_SrdDeviceDestroy ------------------------
(* The same bound as MC_SrdDevice: two writes, the first in two packets and with immediate data, then two
   sends. Destroy adds no constant of its own. *)
EXTENDS SrdDeviceDestroy, TLC

MCN == 4
MCKind == 1 :> "write" @@ 2 :> "write" @@ 3 :> "send" @@ 4 :> "send"
MCPackets == 1 :> 2 @@ 2 :> 1 @@ 3 :> 1 @@ 4 :> 1
MCImm == 1 :> TRUE @@ 2 :> FALSE @@ 3 :> FALSE @@ 4 :> FALSE
=============================================================================
