/* SPDX-License-Identifier: Apache-2.0 */
/*
 * The trace the stand-in writes under SRDSIM_DEVICE_TRACE, for tools/trace_check.py, and the event log it
 * writes under SRDSIM_DEVICE_EVENTS, for tools/device_monitor.py.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "queue.h"

/*
 * The trace (SRDSIM_DEVICE_TRACE=FILE): one line per step that models/device/SrdDevice.tla names, so that
 * tools/trace_check.py can ask TLC whether what the stand-in did is a behaviour of the model. Every line is
 * one write to a file opened with O_APPEND, so lines from several processes never interleave, and each is
 * written before the step can cause another (a post before its first frame leaves, a placement before the
 * acknowledgement that completes it), so the file's order respects causality.
 *
 *   post SRC DST ID KIND PACKETS IMM    the sender posted operation ID (send, write or read)
 *   place SRC DST ID K                   the target placed packet K (from 1) of operation ID
 *   match SRC DST ID                     the target matched send ID to a receive
 *   ack SRC DST ID STATUS                the target acknowledged ID with device status STATUS
 *   rx SRC DST ID                        the target raised write ID's completion with immediate data
 *   tx SRC DST ID STATUS                 the sender completed ID with device status STATUS
 *
 * SRC and DST are DEVICE:QPN of the sending and the receiving QP.
 */
static int trace_fd = -1;
static pthread_once_t trace_once = PTHREAD_ONCE_INIT;

static void trace_open(void)
{
	const char *path = getenv("SRDSIM_DEVICE_TRACE");

	if (!path || !*path)
		return;
	trace_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
	if (trace_fd < 0)
		dlog("cannot open the trace %s: %s", path, strerror(errno));
}

void trace(const char *fmt, ...)
{
	char line[160];
	va_list ap;
	int n;

	pthread_once(&trace_once, trace_open);
	if (trace_fd < 0)
		return;
	va_start(ap, fmt);
	n = vsnprintf(line, sizeof(line) - 1, fmt, ap);
	va_end(ap);
	if (n < 0 || n >= (int)sizeof(line) - 1)
		return;
	line[n++] = '\n';
	if (write(trace_fd, line, (size_t)n) != n)
		dlog("trace write: %s", strerror(errno));
}

/*
 * The event log (SRDSIM_DEVICE_EVENTS=FILE): one JSON object per line, for tools/device_monitor.py, which checks
 * the device's contract on it. Each line is one write to a file opened with O_APPEND, as the trace's are, and
 * every event is written under its context's lock, so the lines of one context are in the order its steps
 * happened. Every object has "pid" and "ev"; the events and their other fields:
 *
 *   accept  dev qpn op kind        the device took operation op, posted to dev:qpn
 *   end     dev qpn op how [st|why] op ended: how "completed" with device status st, its completion in the
 *                                   send CQ; or how "dropped", for the reason why, with no completion
 *   destroy dev qpn queued          dev:qpn is being destroyed with queued of its ops not yet sent
 *   ack     dev qpn from op [st] [deferred]  the target dev:qpn sent its acknowledgement of op from the QP
 *                                   from; st, when present, is its non-zero device status (an RNR answer,
 *                                   which did not place op); deferred when the destination was full and it
 *                                   is queued instead
 *   visible dev qpn from op         the target pushed the receive completion of op from from into its CQ
 */
static int events_fd = -1;
static pthread_once_t events_once = PTHREAD_ONCE_INIT;

static void events_open(void)
{
	const char *path = getenv("SRDSIM_DEVICE_EVENTS");

	if (!path || !*path)
		return;
	events_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
	if (events_fd < 0)
		dlog("cannot open the event log %s: %s", path, strerror(errno));
}

bool dev_events_on(void)
{
	pthread_once(&events_once, events_open);
	return events_fd >= 0;
}

void dev_event(const char *fmt, ...)
{
	char line[256];
	va_list ap;
	int m, n;

	if (!dev_events_on())
		return;
	m = snprintf(line, sizeof(line), "{\"pid\":%d,", (int)getpid());
	va_start(ap, fmt);
	n = vsnprintf(line + m, sizeof(line) - (size_t)m - 2, fmt, ap);
	va_end(ap);
	if (n < 0 || m + n >= (int)sizeof(line) - 2) {
		dlog("event too long for the log, dropped");
		return;
	}
	n += m;
	line[n++] = '}';
	line[n++] = '\n';
	if (write(events_fd, line, (size_t)n) != n)
		dlog("event write: %s", strerror(errno));
}
