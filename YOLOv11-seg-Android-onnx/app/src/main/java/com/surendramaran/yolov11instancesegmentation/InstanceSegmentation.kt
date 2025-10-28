package com.surendramaran.yolov11instancesegmentation

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import ai.onnxruntime.*
import com.surendramaran.yolov11instancesegmentation.ImageUtils.scaleMask
import kotlin.math.*
import java.nio.FloatBuffer
import android.util.Log

class InstanceSegmentation(
    context: Context,
    modelPath: String,
    private val listener: InstanceSegmentationListener,
    private val message: (String) -> Unit
) {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val labels = mutableListOf<String>()
    private var inputWidth = 0
    private var inputHeight = 0

    init {
        session = env.createSession(modelPath, OrtSession.SessionOptions())

        // COCO labels
        labels.addAll(
            listOf(
                "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
                "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog",
                "horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
                "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
                "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
                "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
                "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant",
                "bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone",
                "microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
                "teddy bear","hair drier","toothbrush"
            )
        )

        val inputInfo = session.inputInfo.values.first().info as TensorInfo
        val shape = inputInfo.shape
        inputHeight = shape[2].toInt()
        inputWidth = shape[3].toInt()
    }

    fun close() {
        session.close()
        env.close()
    }

    fun invoke(frame: Bitmap) {
        val TAG = "InstanceSegmentation"

        val startPre = SystemClock.uptimeMillis()
        val resized = Bitmap.createScaledBitmap(frame, inputWidth, inputHeight, false)
        val inputTensor = preprocess(resized)
        val inputs = mapOf(session.inputNames.iterator().next() to inputTensor)
        val preTime = SystemClock.uptimeMillis() - startPre
        Log.d(TAG, "Preprocessing done in $preTime ms")

        val startInfer = SystemClock.uptimeMillis()
        val results = session.run(inputs)
        val inferTime = SystemClock.uptimeMillis() - startInfer
        Log.d(TAG, "Inference done in $inferTime ms")

        // --- DEBUG BLOCK: inspect raw outputs and small samples ---
        try {
            fun inferShape(obj: Any?): String {
                if (obj == null) return "null"
                return when (obj) {
                    is Array<*> -> {
                        val first = obj.firstOrNull()
                        val rest = inferShape(first)
                        val len = obj.size
                        if (rest == "null") "[$len]" else "[$len x $rest]"
                    }
                    is FloatArray -> "[${obj.size}]"
                    is Float -> "[1]"
                    is java.lang.Float -> "[1]"
                    else -> obj.javaClass.simpleName
                }
            }
            fun sampleValues(obj: Any?, limit: Int = 20): String {
                if (obj == null) return "null"
                return when (obj) {
                    is Array<*> -> {
                        var cur: Any? = obj
                        while (cur is Array<*> && (cur as Array<*>).isNotEmpty()) {
                            cur = (cur as Array<*>)[0]
                        }
                        when (cur) {
                            is FloatArray -> cur.take(limit).joinToString(", ")
                            is java.lang.Float -> cur.toString()
                            else -> "unavailable"
                        }
                    }
                    is FloatArray -> obj.take(limit).joinToString(", ")
                    is Float -> obj.toString()
                    is java.lang.Float -> obj.toString()
                    else -> "unsupported(${obj.javaClass.simpleName})"
                }
            }

            val boxesTensorRaw = results[0].value
            val protoRaw = results[1].value

            Log.d(TAG, "Raw boxes class = ${boxesTensorRaw?.javaClass}, inferred shape = ${inferShape(boxesTensorRaw)}")
            Log.d(TAG, "Sample boxes first values = ${sampleValues(boxesTensorRaw, 20)}")
            Log.d(TAG, "Raw proto class = ${protoRaw?.javaClass}, inferred shape = ${inferShape(protoRaw)}")
            Log.d(TAG, "Sample proto first values = ${sampleValues(protoRaw, 10)}")
        } catch (e: Exception) {
            Log.e(TAG, "Debugging outputs failed", e)
        }
        // --- END DEBUG BLOCK ---

        val startPost = SystemClock.uptimeMillis()
        try {
            val boxesTensorRaw = results[0].value
            val protoRaw = results[1].value
            Log.d(TAG, "Raw boxes: ${boxesTensorRaw?.javaClass}, proto: ${protoRaw?.javaClass}")

            val boxesTensor = parseBoxes(boxesTensorRaw)
            val maskProto = parseProto(protoRaw)
            Log.d(TAG, "Parsed boxes: ${boxesTensor.size} x ${boxesTensor[0].size}, proto: ${maskProto.size} x ${maskProto[0].size} x ${maskProto[0][0].size}")


            val (boxes, scores, classIds, maskWeights) = processDetections(
                boxesTensor,
                maskProto.size,
                inputWidth,
                inputHeight,
                frame.width,
                frame.height
            )

            Log.d(TAG, "Boxes after detection: ${boxes.size}")

            val segmentationResults = if (boxes.isEmpty()) {
                listener.onEmpty()
                Log.d(TAG, "No detections after filtering and NMS")
                emptyList()
            } else {
                boxes.indices.map { i ->
                    Log.d(TAG, "Detected box $i: class=${labels[classIds[i]]}, score=${"%.3f".format(scores[i])}, box=[${boxes[i][0].toInt()}, ${boxes[i][1].toInt()}, ${boxes[i][2].toInt()}, ${boxes[i][3].toInt()}]")


                    val mask = buildMask(frame.width, frame.height, boxes[i], maskWeights[i], maskProto)

                    SegmentationResult(
                        box = Output0(
                            x1 = boxes[i][0], y1 = boxes[i][1],
                            x2 = boxes[i][2], y2 = boxes[i][3],
                            cx = (boxes[i][0] + boxes[i][2]) / 2f,
                            cy = (boxes[i][1] + boxes[i][3]) / 2f,
                            w = boxes[i][2] - boxes[i][0],
                            h = boxes[i][3] - boxes[i][1],
                            cnf = scores[i],
                            cls = classIds[i],
                            clsName = labels[classIds[i]],
                            maskWeight = maskWeights[i].toList()
                        ),
                        mask = mask
                    )
                }

            }

            val postTime = SystemClock.uptimeMillis() - startPost
            Log.d(TAG, "Post-processing done in $postTime ms")

            listener.onDetect(
                preProcessTime = preTime,
                interfaceTime = inferTime,
                postProcessTime = postTime,
                results = segmentationResults
            )

        } catch (e: Exception) {
            listener.onError("Inference failed: ${e.message}")
            Log.e(TAG, "Inference exception", e)
        } finally {
            try { inputTensor.close() } catch (_: Exception) {}
        }
    }


    private fun preprocess(bitmap: Bitmap): OnnxTensor {
        // ensure bitmap has same dims as inputWidth/inputHeight (you already resize before calling this)
        val hw = inputWidth * inputHeight
        // NCHW float array
        val data = FloatArray(1 * 3 * hw)

        // read pixels once (ARGB packed ints)
        val pixels = IntArray(hw)
        bitmap.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        // Fill channel-major (NCHW): first all R, then all G, then all B
        // Python did: cv2.cvtColor(BGR->RGB), resize, /255, transpose(2,0,1)
        // Here we produce exactly [1, 3, H, W] with R,G,B channels scaled to 0..1
        for (y in 0 until inputHeight) {
            val rowOffset = y * inputWidth
            for (x in 0 until inputWidth) {
                val px = pixels[rowOffset + x]
                // extract channels from Android ARGB int (ARGB_8888)
                val r = ((px shr 16) and 0xFF) / 255.0f
                val g = ((px shr 8) and 0xFF) / 255.0f
                val b = (px and 0xFF) / 255.0f

                // NCHW indexing:
                // indexR = 0*H*W + y*W + x
                // indexG = 1*H*W + y*W + x
                // indexB = 2*H*W + y*W + x
                val idxBase = y * inputWidth + x
                data[0 * hw + idxBase] = r
                data[1 * hw + idxBase] = g
                data[2 * hw + idxBase] = b
            }
        }

        // debug: min/max of input (optional)
        var minV = Float.MAX_VALUE
        var maxV = -Float.MAX_VALUE
        var sum = 0.0
        for (v in data) {
            if (v < minV) minV = v
            if (v > maxV) maxV = v
            sum += v
        }
        val avg = sum / data.size
        Log.d("InstanceSegmentation", "Input tensor stats -> min=$minV, max=$maxV, avg=$avg")

        val fb = FloatBuffer.wrap(data)
        val shape = longArrayOf(1, 3, inputHeight.toLong(), inputWidth.toLong())
        return OnnxTensor.createTensor(env, fb, shape)
    }

    // Robust parsing of boxes: expected input (1, 116, N) -> result: N x 116
    private fun parseBoxes(value: Any?): Array<FloatArray> {
        // Expected shape: [1, 116, 8400] -> convert to [8400, 116]
        val arr1 = value as? Array<*> ?: throw IllegalArgumentException("Unexpected boxes tensor type: ${value?.javaClass}")
        val raw = arr1[0] as? Array<FloatArray> ?: throw IllegalArgumentException("Unexpected boxes inner type")
        val numChannels = raw.size        // 116
        val numPreds = raw[0].size        // 8400

        val result = Array(numPreds) { FloatArray(numChannels) }
        for (c in 0 until numChannels) {
            val channel = raw[c]
            for (n in 0 until numPreds) {
                result[n][c] = channel[n]
            }
        }

        return result // shape [8400, 116]
    }


    private fun parseProto(value: Any?): Array<Array<FloatArray>> {
        val arr1 = value as? Array<*> ?: throw IllegalArgumentException("Unexpected proto tensor type: ${value?.javaClass}")
        @Suppress("UNCHECKED_CAST")
        return arr1[0] as? Array<Array<FloatArray>>
            ?: throw IllegalArgumentException("Unexpected proto inner type")
    }

    // Try to discover a stride set that sums to the number of predictions; fall back to default [8,16,32].
    private fun guessStrides(totalPreds: Int, inputW: Int, inputH: Int): IntArray {
        val candidates = listOf(
            intArrayOf(8, 16, 32),
            intArrayOf(4, 8, 16, 32),
            intArrayOf(16, 32),
            intArrayOf(32),
            intArrayOf(8, 16) // fallback combos
        )
        for (cand in candidates) {
            var sum = 0
            for (s in cand) {
                val gw = inputW / s
                val gh = inputH / s
                sum += gw * gh
            }
            if (sum == totalPreds) {
                return cand
            }
        }
        // Last resort: compute a single stride approximating sqrt grid
        val approxStride = max(1, inputW / sqrt(totalPreds.toDouble()).roundToInt())
        return intArrayOf(approxStride)
    }

    private fun sigmoid(x: Float): Float = 1f / (1f + exp(-x))

    private fun processDetections(
        boxes: Array<FloatArray>,
        numMasks: Int,
        inputW: Int,
        inputH: Int,
        frameW: Int,
        frameH: Int
    ): Quadruple<List<FloatArray>, List<Float>, List<Int>, List<FloatArray>> {

        val bxs = mutableListOf<FloatArray>()
        val scores = mutableListOf<Float>()
        val classes = mutableListOf<Int>()
        val maskWeightsList = mutableListOf<FloatArray>()
        val numClasses = labels.size

        if (boxes.isEmpty()) {
            Log.w("InstanceSegmentation", "No boxes tensor rows.")
            return Quadruple(emptyList(), emptyList(), emptyList(), emptyList())
        }

        // Determine expected row lengths
        val expectedNoObjLen = 4 + numClasses + numMasks
        val expectedWithObjLen = 5 + numClasses + numMasks
        val sampleRow = boxes[0]
        val hasObj = when (sampleRow.size) {
            expectedNoObjLen -> false
            expectedWithObjLen -> true
            else -> {
                Log.w("InstanceSegmentation", "Unexpected row length ${sampleRow.size}; expected $expectedNoObjLen or $expectedWithObjLen. Assuming no objectness.")
                false
            }
        }
        Log.d("InstanceSegmentation", "Detected hasObj=$hasObj, rowLen=${sampleRow.size}, numClasses=$numClasses, numMasks=$numMasks")

        // IMPORTANT: The exported ONNX used in your Python code returns rows already in the "prediction" format:
        // [cx, cy, w, h, class_0, class_1, ..., class_{numClasses-1}, mask_coeff_0, ... mask_coeff_{numMasks-1}]
        // So: DO NOT apply sigmoid to class logits or do grid-style decoding. Use raw class scores as in Python.

        for ((i, row) in boxes.withIndex()) {
            // defensive length check
            if (row.size < 4 + numClasses + numMasks) continue

            // In this export row[0..3] are cx, cy, w, h (already in input-image scale)
            val cx = row[0]
            val cy = row[1]
            val w = row[2]
            val h = row[3]

            // class raw slice: index depends on whether objectness column is present
            val clsStart = if (hasObj) 5 else 4
            val clsEnd = clsStart + numClasses

            // Directly use raw class scores (don't sigmoid) — matches the Python code you posted
            val clsRaw = row.sliceArray(clsStart until clsEnd)

            // determine best class and score (no sigmoid)
            val maxPair = clsRaw.withIndex().maxByOrNull { it.value } ?: continue
            val clsIdx = maxPair.index.coerceIn(0, labels.size - 1)
            val score = maxPair.value

            // Debug first few rows to validate values
            if (i < 10) {
                val rawSample = clsRaw.take(8).joinToString(", ") { "%.6f".format(it) }
                //Log.d("InstanceSegmentation", "Row[$i] raw cx=${"%.3f".format(cx)} cy=${"%.3f".format(cy)} w=${"%.3f".format(w)} h=${"%.3f".format(h)} best=${labels[clsIdx]} score=${"%.6f".format(score)} rawSample=[$rawSample]")
            }

            if (i < 20) {
                Log.d("BBoxCheck", "Row[$i]: class=${labels[clsIdx]} rawScore=$score cx=$cx cy=$cy w=$w h=$h")
            }

            if (score < CONF_THRESHOLD) continue

            // convert xywh -> xyxy in input-scale
            var x1 = cx - w / 2f
            var y1 = cy - h / 2f
            var x2 = cx + w / 2f
            var y2 = cy + h / 2f

            // YOLOv11 ONNX already outputs absolute coordinates (pixel scale)
// So we just rescale directly from model input size to frame size
            val scaleX = frameW.toFloat() / inputW.toFloat()
            val scaleY = frameH.toFloat() / inputH.toFloat()

            x1 *= scaleX
            x2 *= scaleX
            y1 *= scaleY
            y2 *= scaleY

            // clamp to frame
            x1 = x1.coerceIn(0f, frameW.toFloat())
            y1 = y1.coerceIn(0f, frameH.toFloat())
            x2 = x2.coerceIn(0f, frameW.toFloat())
            y2 = y2.coerceIn(0f, frameH.toFloat())

            if (i < 10 && (x2 - x1 > frameW || y2 - y1 > frameH)) {
                Log.w("InstanceSegmentation", "⚠️ Box[$i] too large: [$x1,$y1,$x2,$y2], frame=($frameW,$frameH)")
            }
            if (i < 5) Log.d("BBoxFix", "box[$i] -> ($x1,$y1,$x2,$y2)")

            // mask weights come after class scores
            val maskWeights = row.sliceArray(clsEnd until row.size)

            bxs.add(floatArrayOf(x1, y1, x2, y2))
            scores.add(score)
            classes.add(clsIdx)
            maskWeightsList.add(maskWeights)
        }

        Log.d("InstanceSegmentation", "Detections before NMS: ${bxs.size}")
        val keep = nms(bxs, scores)
        Log.d("InstanceSegmentation", "Detections after NMS: ${keep.size}")

        return Quadruple(
            keep.map { bxs[it] },
            keep.map { scores[it] },
            keep.map { classes[it] },
            keep.map { maskWeightsList[it] }
        )
    }



    private fun nms(boxes: List<FloatArray>, scores: List<Float>): List<Int> {
        val indices = scores.indices.sortedByDescending { scores[it] }.toMutableList()
        val keep = mutableListOf<Int>()
        while (indices.isNotEmpty()) {
            val i = indices.removeAt(0)
            keep.add(i)
            val it = indices.iterator()
            while (it.hasNext()) {
                val j = it.next()
                if (iou(boxes[i], boxes[j]) >= IOU_THRESHOLD) it.remove()
            }
        }
        return keep
    }

    private fun iou(a: FloatArray, b: FloatArray): Float {
        val x1 = max(a[0], b[0])
        val y1 = max(a[1], b[1])
        val x2 = min(a[2], b[2])
        val y2 = min(a[3], b[3])
        val inter = max(0f, x2 - x1) * max(0f, y2 - y1)
        val union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return if (union > 0) inter / union else 0f
    }

    // returns a cropped mask (boxH x boxW) aligned to the box top-left (x1,y1)
// In InstanceSegmentation.kt — replace buildMask with this
    private fun buildMask(
        frameWidth: Int,
        frameHeight: Int,
        box: FloatArray,
        maskWeights: FloatArray,
        proto: Array<Array<FloatArray>>
    ): Array<FloatArray> {
        val protoChannels = proto.size
        val protoH = proto[0].size
        val protoW = proto[0][0].size
        val hw = protoH * protoW

        val channels = min(maskWeights.size, protoChannels)

        // Flatten proto C x (H*W)
        val protoFlat = Array(protoChannels) { FloatArray(hw) }
        for (c in 0 until protoChannels) {
            var idx = 0
            for (y in 0 until protoH) {
                for (x in 0 until protoW) {
                    protoFlat[c][idx++] = proto[c][y][x]
                }
            }
        }

        // Linear combination: maskFlat = maskWeights @ protoFlat
        val maskFlat = FloatArray(hw) { 0f }
        for (c in 0 until channels) {
            val w = maskWeights[c]
            val pf = protoFlat[c]
            for (k in 0 until hw) {
                maskFlat[k] += w * pf[k]
            }
        }

        // Apply sigmoid
        for (i in maskFlat.indices) maskFlat[i] = 1f / (1f + exp(-maskFlat[i]))

        // Reshape to proto HxW
        val mask2D = Array(protoH) { y ->
            FloatArray(protoW) { x ->
                maskFlat[y * protoW + x]
            }
        }

        // SCALE to full frame: use (height, width) order
        val maskResized = mask2D.scaleMask(frameHeight, frameWidth) // [frameHeight][frameWidth]

        // Prepare full-frame final mask
        val finalMask = Array(frameHeight) { FloatArray(frameWidth) { 0f } }

        // box coords (clamped)
        val x1 = box[0].toInt().coerceIn(0, frameWidth - 1)
        val y1 = box[1].toInt().coerceIn(0, frameHeight - 1)
        val x2 = box[2].toInt().coerceIn(0, frameWidth)
        val y2 = box[3].toInt().coerceIn(0, frameHeight)

        // Copy thresholded values safely into finalMask
        for (y in y1 until y2) {
            if (y !in maskResized.indices) continue
            val row = maskResized[y]
            for (x in x1 until x2) {
                if (x !in row.indices) continue
                finalMask[y][x] = if (row[x] > 0.5f) 1f else 0f
            }
        }

        return finalMask
    }





    interface InstanceSegmentationListener {
        fun onError(error: String)
        fun onEmpty()
        fun onDetect(interfaceTime: Long, results: List<SegmentationResult>, preProcessTime: Long, postProcessTime: Long)
    }

    companion object {
        private const val CONF_THRESHOLD = 0.25f
        private const val IOU_THRESHOLD = 0.45f
    }

    data class Quadruple<A, B, C, D>(val first: A, val second: B, val third: C, val fourth: D)
}
