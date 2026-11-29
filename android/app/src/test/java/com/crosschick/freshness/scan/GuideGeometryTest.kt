package com.crosschick.freshness.scan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class GuideGeometryTest {

    @Test
    fun boxInView_isCenteredSquare() {
        val b = GuideGeometry.boxInView(1080, 2340)
        assertEquals(756f, b.size, 0.01f)          // 0,7 × sisi pendek 1080
        assertEquals(162f, b.left, 0.01f)
        assertEquals((2340 - 756) / 2f, b.top, 0.01f)
    }

    @Test
    fun cropForBuffer_fullFrame_allRotations_sameSquare() {
        // Buffer 640×480 tanpa ViewPort (cropRect = seluruh buffer): kotak 0,7 × 480 = 336 di tengah.
        for (rot in listOf(0, 90, 180, 270)) {
            val c = GuideGeometry.cropForBuffer(0, 0, 640, 480, 640, 480, rot)
            assertEquals(336, c.side)
            assertEquals(152, c.x0)
            assertEquals(72, c.y0)
            assertEquals(rot, c.rotationDegrees)
        }
    }

    @Test
    fun cropForBuffer_followsAsymmetricCropRect() {
        // ViewPort layar tinggi (potret) pada buffer lanskap 640×480 → cropRect sempit di tengah: 222×480 mulai x=209.
        val c = GuideGeometry.cropForBuffer(209, 0, 222, 480, 640, 480, 90)
        assertEquals(155, c.side)                   // 0,7 × min(222, 480)
        assertEquals(243, c.x0)                     // pusat x = 320 → 320 − 77,5 = 242,5 → dibulatkan ke atas
        assertEquals(163, c.y0)                     // pusat y = 240
        assertTrue(c.x0 >= 209 && c.x0 + c.side <= 209 + 222)
    }

    @Test
    fun cropForBuffer_staysInsideBuffer_andNormalizesRotation() {
        val c = GuideGeometry.cropForBuffer(0, 0, 100, 100, 100, 100, -90, fraction = 1.5f)
        assertEquals(100, c.side)                   // dibatasi sisi buffer
        assertEquals(0, c.x0)
        assertEquals(0, c.y0)
        assertEquals(270, c.rotationDegrees)
    }
}
