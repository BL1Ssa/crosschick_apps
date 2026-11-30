package com.crosschick.freshness.history

import android.os.Bundle
import android.view.LayoutInflater
import android.view.ViewGroup
import android.widget.Toast
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.ListAdapter
import androidx.recyclerview.widget.RecyclerView
import com.crosschick.freshness.R
import com.crosschick.freshness.databinding.ActivityHistoryBinding
import com.crosschick.freshness.databinding.ItemHistoryBinding
import com.crosschick.freshness.result.ResultActivity
import com.crosschick.freshness.ui.BaseActivity
import com.crosschick.freshness.ui.FreshnessUi
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch

/** Daftar lengkap riwayat scan yang tersimpan di HP. Tekan lama untuk menghapus satu; "Hapus semua" di atas. */
class HistoryActivity : BaseActivity() {

    private lateinit var binding: ActivityHistoryBinding
    private lateinit var adapter: HistoryAdapter

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityHistoryBinding.inflate(layoutInflater)
        setContentView(binding.root)
        FreshnessUi.applySystemBarPadding(binding.content)

        adapter = HistoryAdapter(
            scope = lifecycleScope,
            onClick = { startActivity(ResultActivity.forHistory(this, it.id)) },
            onLongClick = ::confirmDelete,
        )
        binding.list.adapter = adapter
        binding.btnBack.setOnClickListener { finish() }
        binding.btnDeleteAll.setOnClickListener { confirmDeleteAll() }
    }

    override fun onResume() {
        super.onResume()
        reload()
    }

    private fun reload() {
        lifecycleScope.launch {
            val items = runCatching { HistoryRepository.all(this@HistoryActivity) }.getOrDefault(emptyList())
            adapter.submitList(items)
            binding.txtEmpty.isVisible = items.isEmpty()
            binding.list.isVisible = items.isNotEmpty()
            binding.btnDeleteAll.isVisible = items.isNotEmpty()
        }
    }

    private fun confirmDelete(r: ScanRecord) {
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.confirm_delete_title)
            .setMessage(R.string.confirm_delete_body)
            .setNegativeButton(R.string.btn_cancel, null)
            .setPositiveButton(R.string.btn_delete) { _, _ ->
                lifecycleScope.launch {
                    HistoryRepository.delete(this@HistoryActivity, r)
                    ThumbnailLoader.evict(r.photoPath)
                    Toast.makeText(this@HistoryActivity, R.string.deleted, Toast.LENGTH_SHORT).show()
                    reload()
                }
            }
            .show()
    }

    private fun confirmDeleteAll() {
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.confirm_delete_all_title)
            .setMessage(R.string.confirm_delete_all_body)
            .setNegativeButton(R.string.btn_cancel, null)
            .setPositiveButton(R.string.history_delete_all) { _, _ ->
                lifecycleScope.launch {
                    HistoryRepository.deleteAll(this@HistoryActivity)
                    Toast.makeText(this@HistoryActivity, R.string.deleted, Toast.LENGTH_SHORT).show()
                    reload()
                }
            }
            .show()
    }
}

private class HistoryAdapter(
    private val scope: CoroutineScope,
    private val onClick: (ScanRecord) -> Unit,
    private val onLongClick: (ScanRecord) -> Unit,
) : ListAdapter<ScanRecord, HistoryAdapter.Holder>(Diff) {

    class Holder(val b: ItemHistoryBinding) : RecyclerView.ViewHolder(b.root)

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int) =
        Holder(ItemHistoryBinding.inflate(LayoutInflater.from(parent.context), parent, false))

    override fun onBindViewHolder(holder: Holder, position: Int) {
        val r = getItem(position)
        HistoryItemBinder.bind(holder.b, r, scope)
        holder.b.card.setOnClickListener { onClick(r) }
        holder.b.card.setOnLongClickListener {
            onLongClick(r)
            true
        }
    }

    private object Diff : DiffUtil.ItemCallback<ScanRecord>() {
        override fun areItemsTheSame(a: ScanRecord, b: ScanRecord) = a.id == b.id
        override fun areContentsTheSame(a: ScanRecord, b: ScanRecord) = a == b
    }
}
