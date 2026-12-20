<script lang="ts">
	import FileText from "@lucide/svelte/icons/file-text";
	import type { ImageManifest } from "#lib/types.ts";

	let { manifest }: { manifest: ImageManifest } = $props();
	const notes = $derived(manifest.notes ?? []);
	const files = $derived(manifest.skipped ?? []);
	const count = $derived(manifest.skipped_count ?? files.length);
	let dialog = $state<HTMLDialogElement>();
</script>

{#if count || notes.length}
	<button class="btn btn-ghost" aria-haspopup="dialog" onclick={() => dialog?.showModal()}>
		<FileText size={13} /> Ingest log
	</button>
	<dialog
		bind:this={dialog}
		class="panel fixed inset-0 m-auto w-[min(36rem,calc(100%-2rem))] p-0 text-ink backdrop:bg-black/60"
		aria-labelledby="ingest-title"
	>
		<h2 class="panel-title" id="ingest-title">Ingest log</h2>
		<div class="flex max-h-[65dvh] flex-col gap-3 overflow-y-auto p-4 [overflow-wrap:anywhere]">
			{#each notes as note, index (index)}
				<p>{note}</p>
			{/each}
			{#if count}
				<div>
					<h3 class="font-medium">{count === 1 ? "1 file skipped" : `${count} files skipped`}</h3>
					<p class="text-ink-dim">
						{count === 1 ? "This file was not an image slice." : "These files were not image slices."}
						{#if files.length && files.length < count}Showing {files.length} of {count} filenames.{/if}
					</p>
					{#if files.length}
						<ul class="mt-2 space-y-1 font-mono text-2xs">
							{#each files as file, index (index)}
								<li>{file}</li>
							{/each}
						</ul>
					{/if}
				</div>
			{/if}
		</div>
		<form method="dialog" class="flex justify-end border-t border-edge p-2">
			<button class="btn">Close</button>
		</form>
	</dialog>
{/if}
