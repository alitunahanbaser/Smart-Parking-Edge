package com.okan.smartparkingedge

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.Executors

class EventSender(
    context: Context,
    private val endpoint: String,
    private val lot: String,
    private val apiKey: String
) {
    private val prefs = context.getSharedPreferences("PendingEvents2", Context.MODE_PRIVATE)
    private val executor = Executors.newSingleThreadExecutor()
    private val lock = Any()
    private val queue = ArrayList<JSONObject>()
    private var running = false

    init {
        val saved = prefs.getString("queue", null)
        if (saved != null) {
            try {
                val arr = JSONArray(saved)
                for (i in 0 until arr.length()) queue.add(arr.getJSONObject(i))
            } catch (e: Exception) {
                queue.clear()
            }
        }
    }

    fun enqueue(plate: String) {
        val fmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US)
        fmt.timeZone = TimeZone.getTimeZone("Europe/Istanbul")
        val item = JSONObject()
        item.put("plate", plate)
        item.put("timestamp", fmt.format(Date()))
        item.put("lot", lot)
        synchronized(lock) {
            queue.add(item)
            while (queue.size > 200) queue.removeAt(0)
            persist()
        }
        flush()
    }

    fun flush() {
        synchronized(lock) {
            if (running) return
            running = true
        }
        executor.execute {
            try {
                while (true) {
                    val item = synchronized(lock) {
                        val first = queue.firstOrNull()
                        if (first == null) running = false
                        first
                    } ?: return@execute
                    val code = post(item)
                    if (code in 200..299 || code == 400 || code == 422) {
                        synchronized(lock) {
                            if (queue.isNotEmpty()) queue.removeAt(0)
                            persist()
                        }
                    } else {
                        Thread.sleep(5000)
                    }
                }
            } catch (e: Exception) {
                synchronized(lock) { running = false }
            }
        }
    }

    private fun persist() {
        prefs.edit().putString("queue", JSONArray(queue).toString()).apply()
    }

    private fun post(item: JSONObject): Int {
        var conn: HttpURLConnection? = null
        try {
            conn = URL(endpoint).openConnection() as HttpURLConnection
            conn.requestMethod = "POST"
            conn.connectTimeout = 8000
            conn.readTimeout = 8000
            conn.doOutput = true
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            conn.setRequestProperty("X-Device-Key", apiKey)
            conn.outputStream.use { it.write(item.toString().toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            val body = try {
                (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.use { it.readText() } ?: ""
            } catch (e: Exception) { "" }
            android.util.Log.d("SEND", "code=$code item=$item resp=$body")
            return code
        } catch (e: Exception) {
            android.util.Log.e("SEND", "failed: ${e.message}")
            return -1
        } finally {
            conn?.disconnect()
        }
    }
}