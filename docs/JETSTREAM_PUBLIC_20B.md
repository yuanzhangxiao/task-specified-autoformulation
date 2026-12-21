# Running a short 20B batch on an existing Jetstream2 H100

The [foreground launcher](../scripts/jetstream/public_batch.py) reuses the
request manifests prepared for ACES. Run the fits on the local machine after
the GPU is shelved. This path requires a dedicated, already provisioned VM.
The launcher cannot create, rebuild, repair or delete machines. Its automated
tests use simulated cloud and model responses. A real cloud run is still
needed to qualify this route.

## Budgeting an optional run

Check the [current flavor table](https://docs.jetstream-cloud.org/general/vmsizes/)
and confirm the allocation already has H100 access before exchanging credits.
The listed rate for a single `g5.xl` H100 is 128 GPU SUs per active hour.
Allowing four hours including setup would require 512 GPU SUs, or 512
ACCESS credits at the [published exchange rate](https://docs.jetstream-cloud.org/general/access/).
Shelving stops compute charges. A stopped VM still consumes half its
normal rate. The completed December 21 family trial used ACES for all
17 requests and required no Jetstream2 exchange.

## Which VM is safe to use?

Use a previously verified, idle, single-H100 `g5.xl` with the Docker image,
offline weights, and folder layout in the
[earlier compatibility check](JETSTREAM_CONSTRUCTION_COMPATIBILITY.md).
With OpenStack control the launcher requires `SHELVED` or `SHELVED_OFFLOADED`,
no active cloud task,
the specified UUID and name, and the expected instance type. It will
refuse a running, stopped, suspended, locked, or failed VM.

If Exosphere shows **ERROR / NoState**, keep the original VM and disks.
This state does not establish that GPU charges have stopped. Use
[Jetstream2 support](https://docs.jetstream-cloud.org/overview/support/) to
check the fault, SU usage, and whether the VM can be restored to a shelved
state with its data intact. [Exosphere deletion](https://docs.jetstream-cloud.org/ui/exo/manage/)
permanently removes the root disk. Do not infer that a backup exists from
the absence of a power state.

Use a local OpenStack client with an allocation-specific, expiring
[application credential](https://docs.jetstream-cloud.org/ui/cli/auth/).
Leave time for cleanup before expiry. Keep the credential outside the
repository and off the VM. Configure an SSH alias for the dedicated GPU,
with its verified host key in the local known hosts file. An alias for
a separate CPU VM will not work.

### New instance or manual cloud control

When capacity permits, a separate VM can be created while preserving an
older instance in error. For [Exosphere](https://docs.jetstream-cloud.org/ui/exo/create_instance/)
use one full [Featured Ubuntu 24](https://docs.jetstream-cloud.org/general/featured/)
instance with a single H100, 200 GB custom root disk, and the operator's SSH
public key. Keep the inference port closed externally. The following one-time
setup assumes working Docker, NVIDIA runtime, and a verified SSH alias. It
populates an isolated cache of public files and makes no model requests.
The instance must already be running and incurs charges throughout setup.

~~~bash
ssh "$GPU_SSH_ALIAS" 'mkdir -p "$HOME/af-construction"'
scp scripts/jetstream/verify_weights.py "$GPU_SSH_ALIAS:af-construction/"
ssh "$GPU_SSH_ALIAS" "timeout 18m bash -s -- $GPU_UUID" < scripts/jetstream/prime_public.sh
~~~

If the operator created a dedicated VM in Exosphere and is present to
shelve it, add `--operator-shelves` to the launch command. This bypasses
OpenStack operations and assumes the operator checked the allocation and
server status. The SSH session still checks the VM UUID, GPU, image,
weights and model. An optional `--ssh-config PATH` specifies local SSH
settings for the GPU without changing the ACES connection. In this mode
the operator must **shelve immediately** when the worker exits or if setup
fails. The deadline limits inference only. There is no automatic release,
even if the local process exits cleanly.

## Before spending credits

Use the actual directories containing `generate.json`. This local command
verifies the worker sources, manifests, existing receipts, duplicates and
remaining work. It does not use the network.

~~~bash
python -m scripts.jetstream.public_batch --root "$BATCH"
~~~

For requests already queued on ACES, verify that each current job belongs to
this study and is still pending. Only switch after placing those jobs on
user hold. Keep the held IDs in the same order as the corresponding roots.
An active job, a missing or duplicate queue entry, or an existing remote
response directory blocks the switch. The launcher rechecks holds after the
GPU is ready. Do not release those holds while the VM is serving requests.

The following command spends GPU credits. Supply the dedicated VM's identifiers,
the local SSH alias, the root and the held Slurm ID. Repeat the two batch
arguments for more batches. Use `--never-submitted` in place of the held IDs
only for new batches that have never been submitted anywhere.

~~~bash
python -m scripts.jetstream.public_batch --execute \
    --uuid "$GPU_UUID" --name "$GPU_NAME" --host "$GPU_SSH_ALIAS" \
    --minutes 20 --root "$BATCH" --held-job "$HELD_ID"
~~~

The worker checks the cloud instance ID again over SSH, verifies the cached
weights, and starts a private container with the pinned image, one sequence
and the same 16,384-token limit as the ACES batch. Only loopback ports are
used. The platform record is saved in `jetstream.json`. Docker and the ACES
Apptainer environment are distinct. The same model revision, messages and
seeds do not imply identical outputs.

## On completion or interruption

The local program reserves each call on disk before sending. If the tunnel
breaks, the outstanding call remains reserved, its usage unknown. Repeating
the command skips all saved reservations and results. After any reservations
have been made on Jetstream2, **do not release the matching Slurm jobs**.
Reconcile each held job with the local receipts. Only an entirely unstarted
batch can return to ACES unchanged.

In managed mode the work timer includes startup and runs for at most 30
minutes. Success,
failure, timeout and ordinary termination all lead to a shelving attempt.
The launcher requires two consecutive shelved status readings and retries
status checks for up to ten minutes. Look for `verified SHELVED_OFFLOADED`
or `verified SHELVED`.

**This timer cannot guarantee a credit cap.** Startup, cleanup and provider
delays count. Killing the local process forcibly, losing network access,
or expiring credentials can prevent cleanup. If confirmation is missing,
immediately check the instance in Exosphere and shelve it there if possible.
[Jetstream2 accounting](https://docs.jetstream-cloud.org/general/access/)
charges for stopped and suspended VMs. Only shelving stops compute charges
while preserving the VM. Check the [current rate](https://docs.jetstream-cloud.org/general/vmsizes/)
before launch.
