package com.surendramaran.yolov11instancesegmentation

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import androidx.core.content.ContextCompat
import android.util.Log
import com.surendramaran.yolov11instancesegmentation.ImageUtils.scaleMask

class DrawImages(private val context: Context) {

    private val boxColors = listOf(
        R.color.overlay_orange,
        R.color.overlay_blue,
        R.color.overlay_green,
        R.color.overlay_red,
        R.color.overlay_pink,
        R.color.overlay_cyan,
        R.color.overlay_purple,
        R.color.overlay_gray,
        R.color.overlay_teal,
        R.color.overlay_yellow,
    )

    fun invoke(results: List<SegmentationResult>?, background: Bitmap?): Bitmap {
        val baseBitmap = background ?: return Bitmap.createBitmap(1, 1, Bitmap.Config.ARGB_8888)
        val combined = baseBitmap.copy(Bitmap.Config.ARGB_8888, true)

        results?.forEach { result ->
            val colorResId = boxColors[result.box.cls % boxColors.size]
            applyOverlay(combined, result, colorResId)
        }

        return combined
    }

    private fun applyOverlay(bitmap: Bitmap, result: SegmentationResult, colorResId: Int) {
        val mask = result.mask
        val overlayWidth = bitmap.width
        val overlayHeight = bitmap.height

        // Scale mask if needed
        val scaledMask = if (mask.size != overlayHeight || mask[0].size != overlayWidth)
            mask.scaleMask(overlayWidth, overlayHeight)
        else mask

        val overlayColor = ContextCompat.getColor(context, colorResId)
        val canvas = Canvas(bitmap)
        val paint = Paint().apply { style = Paint.Style.FILL }

        // Draw mask overlay
        for (y in 0 until overlayHeight) {
            for (x in 0 until overlayWidth) {
                if (scaledMask[y][x] > 0.5f) {
                    paint.color = applyTransparentOverlayColor(overlayColor)
                    canvas.drawPoint(x.toFloat(), y.toFloat(), paint)
                }
            }
        }

// Draw bounding box (FIXED: bottom must be y2, not x2)
        val box = result.box

// clamp coords to bitmap bounds and convert to float
        val left = box.x1.coerceIn(0f, overlayWidth.toFloat())
        val top = box.y1.coerceIn(0f, overlayHeight.toFloat())
        val right = box.x2.coerceIn(0f, overlayWidth.toFloat())
        val bottom = box.y2.coerceIn(0f, overlayHeight.toFloat())

// debug - optional (remove when happy)
        Log.d("DrawImages", "Drawing box cls=${box.clsName} coords=[$left,$top,$right,$bottom] overlay=(${overlayWidth},${overlayHeight})")

        val boxPaint = Paint().apply {
            color = overlayColor
            strokeWidth = 3f
            style = Paint.Style.STROKE
        }
        canvas.drawRect(left, top, right, bottom, boxPaint)

// Draw label background + text (uses pixel coords now)
        val textPaint = Paint().apply {
            color = Color.WHITE
            textSize = 16f
            style = Paint.Style.FILL
            isAntiAlias = true
        }
        val textBgPaint = Paint().apply {
            color = overlayColor
            style = Paint.Style.FILL
        }

        val bounds = android.graphics.Rect()
        textPaint.getTextBounds(box.clsName, 0, box.clsName.length, bounds)
        val padding = 4
        val textWidth = bounds.width().toFloat()
        val textHeight = bounds.height().toFloat()
        val labelTop = (top - textHeight - 2 * padding).coerceAtLeast(0f)

        canvas.drawRect(
            left,
            labelTop,
            left + textWidth + 2 * padding,
            labelTop + textHeight + 2 * padding,
            textBgPaint
        )
        canvas.drawText(box.clsName, left + padding, labelTop + textHeight + padding, textPaint)

    }

    private fun applyTransparentOverlayColor(color: Int): Int {
        val alpha = 150
        val r = Color.red(color)
        val g = Color.green(color)
        val b = Color.blue(color)
        return Color.argb(alpha, r, g, b)
    }
}
