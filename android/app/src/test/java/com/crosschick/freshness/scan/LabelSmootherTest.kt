package com.crosschick.freshness.scan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LabelSmootherTest {

    @Test
    fun notReadyDuringWarmup() {
        val s = LabelSmoother(warmupFrames = 8)
        repeat(7) { assertFalse(s.update(0.9f, 5f).ready) }
        val st = s.update(0.9f, 5f)
        assertTrue(st.ready)
        assertTrue(st.spoiled)
    }

    @Test
    fun hysteresis_preventsFlicker() {
        val s = LabelSmoother(alpha = 1f, enterSpoiled = 0.6f, exitSpoiled = 0.4f, warmupFrames = 1)
        assertFalse(s.update(0.3f, null).spoiled)   // keputusan awal: segar
        assertFalse(s.update(0.55f, null).spoiled)  // di antara 0,4–0,6: tetap segar
        assertTrue(s.update(0.65f, null).spoiled)   // > 0,6: berpindah ke tidak segar
        assertTrue(s.update(0.45f, null).spoiled)   // di antara: tetap tidak segar
        assertFalse(s.update(0.35f, null).spoiled)  // < 0,4: kembali segar
    }

    @Test
    fun ema_smoothsSingleOutlier() {
        val s = LabelSmoother(alpha = 0.3f, warmupFrames = 1)
        s.update(0.1f, 4f)
        val st = s.update(0.9f, 4f)                  // satu frame aneh
        assertEquals(0.34f, st.pSpoiled, 1e-4f)      // 0,3·0,9 + 0,7·0,1
        assertFalse(st.spoiled)
    }

    @Test
    fun notMeat_smoothed_withHysteresis_andReset() {
        val s = LabelSmoother(alpha = 0.5f, enterSpoiled = 0.6f, exitSpoiled = 0.4f, warmupFrames = 1)
        assertTrue(s.update(0.1f, null, notMeatFrame = true).notMeat)    // warm-up: EMA 1,0 → bukan daging
        assertTrue(s.update(0.1f, null, notMeatFrame = false).notMeat)   // EMA 0,5: di antara 0,4–0,6 → tetap
        assertFalse(s.update(0.1f, null, notMeatFrame = false).notMeat)  // EMA 0,25 < 0,4 → daging lagi
        assertTrue(s.update(0.1f, null, notMeatFrame = true).notMeat)    // EMA 0,625 > 0,6 → bukan daging
        s.reset()
        val st = s.update(0.1f, null)                                    // default: bukan flag
        assertFalse(st.notMeat)
    }

    @Test
    fun storageHours_nullKeepsPrevious_andResetClears() {
        val s = LabelSmoother(alpha = 0.5f, warmupFrames = 1)
        assertEquals(4f, s.update(0.2f, 4f).storageHours!!, 1e-6f)
        assertEquals(4f, s.update(0.2f, null).storageHours!!, 1e-6f)
        assertEquals(5f, s.update(0.2f, 6f).storageHours!!, 1e-6f)
        s.reset()
        val st = s.update(0.2f, null)
        assertNull(st.storageHours)
        assertEquals(1, st.frames)
    }
}
