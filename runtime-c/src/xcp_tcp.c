/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 The Jaxility Authors
 *
 * xcp_tcp.c — an XCP on TCP slave for the deployed loop (jaxility_runtime/xcp.h).
 *
 * Built into the runtime only with JX_RUNTIME_XCP. The command set and the
 * DAQ list are the step server's slave's (jaxility.tunable); the memory is
 * the controller's segments, and the slave runs inside the loop's thread:
 * jx_xcp_poll (before a step) answers what arrived without blocking, and
 * jx_xcp_event (after it) sends the DAQ sample.
 */
#define _POSIX_C_SOURCE 200809L
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#include "jaxility_runtime/xcp.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef MSG_NOSIGNAL
#define JX_SEND_FLAGS MSG_NOSIGNAL
#else
#define JX_SEND_FLAGS 0
#endif

#define JX_MAX_CTO 255
#define JX_MAX_DTO 1024
#define JX_MAX_ENTRIES 64

static jx_xcp_segment_t jx_seg[JX_XCP_MAX_SEGMENTS];
static int jx_n_seg = 0;
static int jx_listen_fd = -1;
static int jx_fd = -1;
static unsigned char jx_rx[4 + 65536];
static size_t jx_rx_have = 0;
static unsigned short jx_ctr = 0;
static unsigned int jx_mta_ext = 0, jx_mta = 0;
static int jx_daq = 0, jx_odt = 0, jx_n_entries = 0, jx_daq_ptr = 0;
static int jx_selected = 0, jx_running = 0;
static unsigned int jx_entry_addr[JX_MAX_ENTRIES];
static unsigned int jx_entry_ext[JX_MAX_ENTRIES];
static unsigned int jx_entry_size[JX_MAX_ENTRIES];

static unsigned char *jx_memory(unsigned int ext, unsigned int addr,
                                unsigned int n, int write) {
    unsigned int seg = addr >> 16, off = addr & 0xFFFFu;
    if (ext != 0 || (int)seg >= jx_n_seg) {
        return NULL;
    }
    if (write && !jx_seg[seg].writable) {
        return NULL;
    }
    if ((size_t)off + n > jx_seg[seg].size) {
        return NULL;
    }
    return jx_seg[seg].base + off;
}

static void jx_drop(void) {
    if (jx_fd >= 0) {
        close(jx_fd);
    }
    jx_fd = -1;
    jx_rx_have = 0;
    jx_running = 0;
}

static void jx_send(const unsigned char *pkt, unsigned int len) {
    unsigned char frame[4 + JX_MAX_DTO];
    size_t done = 0;
    if (jx_fd < 0) {
        return;
    }
    frame[0] = (unsigned char)(len & 0xFFu);
    frame[1] = (unsigned char)(len >> 8);
    frame[2] = (unsigned char)(jx_ctr & 0xFFu);
    frame[3] = (unsigned char)(jx_ctr >> 8);
    jx_ctr++;
    memcpy(frame + 4, pkt, len);
    while (done < (size_t)len + 4) {
        ssize_t n = send(jx_fd, frame + done, (size_t)len + 4 - done, JX_SEND_FLAGS);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) {
                continue;
            }
            jx_drop();
            return;
        }
        done += (size_t)n;
    }
}

static void jx_err(unsigned char code) {
    unsigned char p[2];
    p[0] = 0xFE;
    p[1] = code;
    jx_send(p, 2);
}

static unsigned int jx_u16(const unsigned char *p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8);
}

static unsigned int jx_u32(const unsigned char *p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8)
        | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

/* XCP's error codes: CMD_SYNCH 0x00, CMD_UNKNOWN 0x20, CMD_SYNTAX 0x21,
 * OUT_OF_RANGE 0x22, WRITE_PROTECTED 0x23, SEQUENCE 0x29, DAQ_CONFIG 0x2A,
 * MEMORY_OVERFLOW 0x30. */
static void jx_command(const unsigned char *c, unsigned int len) {
    unsigned char r[JX_MAX_CTO];
    unsigned char *mem;
    unsigned int n;
    if (len < 1) {
        return;
    }
    r[0] = 0xFF;
    switch (c[0]) {
    case 0xFF: /* CONNECT */
        r[1] = 0x05; /* CAL/PAG and DAQ */
        r[2] = 0x00; /* Intel byte order, byte granularity */
        r[3] = JX_MAX_CTO;
        r[4] = (unsigned char)(JX_MAX_DTO & 0xFF);
        r[5] = (unsigned char)(JX_MAX_DTO >> 8);
        r[6] = 1; /* protocol layer version */
        r[7] = 1; /* transport layer version */
        jx_send(r, 8);
        return;
    case 0xFE: /* DISCONNECT */
        jx_running = 0;
        jx_send(r, 1);
        return;
    case 0xFD: /* GET_STATUS */
        r[1] = (unsigned char)(jx_running ? 0x40 : 0x00); /* DAQ_RUNNING */
        r[2] = 0; /* no resource is protected */
        r[3] = 0;
        r[4] = 0;
        r[5] = 0;
        jx_send(r, 6);
        return;
    case 0xFC: /* SYNCH */
        jx_err(0x00);
        return;
    case 0xF6: /* SET_MTA */
        if (len < 8) { jx_err(0x21); return; }
        jx_mta_ext = c[3];
        jx_mta = jx_u32(c + 4);
        jx_send(r, 1);
        return;
    case 0xF5: /* UPLOAD */
        if (len < 2 || c[1] > JX_MAX_CTO - 1) { jx_err(0x22); return; }
        n = c[1];
        mem = jx_memory(jx_mta_ext, jx_mta, n, 0);
        if (mem == NULL) { jx_err(0x22); return; }
        memcpy(r + 1, mem, n);
        jx_mta += n;
        jx_send(r, 1 + n);
        return;
    case 0xF4: /* SHORT_UPLOAD */
        if (len < 8 || c[1] > JX_MAX_CTO - 1) { jx_err(0x22); return; }
        n = c[1];
        mem = jx_memory(c[3], jx_u32(c + 4), n, 0);
        if (mem == NULL) { jx_err(0x22); return; }
        memcpy(r + 1, mem, n);
        jx_send(r, 1 + n);
        return;
    case 0xF0: /* DOWNLOAD */
        if (len < 2 || len < 2 + (unsigned int)c[1]) { jx_err(0x21); return; }
        n = c[1];
        if (jx_memory(jx_mta_ext, jx_mta, n, 0) != NULL
            && jx_memory(jx_mta_ext, jx_mta, n, 1) == NULL) {
            jx_err(0x23);
            return;
        }
        mem = jx_memory(jx_mta_ext, jx_mta, n, 1);
        if (mem == NULL) { jx_err(0x22); return; }
        memcpy(mem, c + 2, n);
        jx_mta += n;
        jx_send(r, 1);
        return;
    case 0xDA: /* GET_DAQ_PROCESSOR_INFO */
        r[1] = 0x01; /* dynamic DAQ configuration */
        r[2] = 1; /* MAX_DAQ */
        r[3] = 0;
        r[4] = 1; /* MAX_EVENT_CHANNEL: the step */
        r[5] = 0;
        r[6] = 0; /* MIN_DAQ */
        r[7] = 0; /* identification field: absolute ODT number */
        jx_send(r, 8);
        return;
    case 0xD6: /* FREE_DAQ */
        jx_daq = jx_odt = jx_n_entries = jx_daq_ptr = 0;
        jx_selected = jx_running = 0;
        jx_send(r, 1);
        return;
    case 0xD5: /* ALLOC_DAQ */
        if (len < 4) { jx_err(0x21); return; }
        if (jx_u16(c + 2) != 1) { jx_err(0x30); return; }
        jx_daq = 1;
        jx_send(r, 1);
        return;
    case 0xD4: /* ALLOC_ODT */
        if (len < 5) { jx_err(0x21); return; }
        if (!jx_daq) { jx_err(0x29); return; }
        if (jx_u16(c + 2) != 0 || c[4] != 1) { jx_err(0x30); return; }
        jx_odt = 1;
        jx_send(r, 1);
        return;
    case 0xD3: /* ALLOC_ODT_ENTRY */
        if (len < 6) { jx_err(0x21); return; }
        if (!jx_odt) { jx_err(0x29); return; }
        if (jx_u16(c + 2) != 0 || c[4] != 0 || c[5] > JX_MAX_ENTRIES) {
            jx_err(0x30);
            return;
        }
        jx_n_entries = c[5];
        jx_send(r, 1);
        return;
    case 0xE2: /* SET_DAQ_PTR */
        if (len < 6) { jx_err(0x21); return; }
        if (jx_u16(c + 2) != 0 || c[4] != 0 || c[5] >= jx_n_entries) {
            jx_err(0x22);
            return;
        }
        jx_daq_ptr = c[5];
        jx_send(r, 1);
        return;
    case 0xE1: /* WRITE_DAQ */
        if (len < 8) { jx_err(0x21); return; }
        if (jx_daq_ptr >= jx_n_entries || c[1] != 0xFF
            || jx_memory(c[3], jx_u32(c + 4), c[2], 0) == NULL) {
            jx_err(0x22);
            return;
        }
        jx_entry_size[jx_daq_ptr] = c[2];
        jx_entry_ext[jx_daq_ptr] = c[3];
        jx_entry_addr[jx_daq_ptr] = jx_u32(c + 4);
        jx_daq_ptr++;
        jx_send(r, 1);
        return;
    case 0xE0: /* SET_DAQ_LIST_MODE */
        if (len < 8) { jx_err(0x21); return; }
        if (jx_u16(c + 2) != 0 || jx_u16(c + 4) != 0) { jx_err(0x22); return; }
        jx_send(r, 1);
        return;
    case 0xDE: /* START_STOP_DAQ_LIST */
        if (len < 4) { jx_err(0x21); return; }
        if (jx_u16(c + 2) != 0 || jx_n_entries == 0) { jx_err(0x2A); return; }
        if (c[1] == 0) {
            jx_running = 0;
        } else if (c[1] == 1) {
            jx_running = 1;
        } else {
            jx_selected = 1;
        }
        r[1] = 0; /* FIRST_PID */
        jx_send(r, 2);
        return;
    case 0xDD: /* START_STOP_SYNCH */
        if (len < 2) { jx_err(0x21); return; }
        if (c[1] == 1) {
            jx_running = jx_selected;
        } else {
            jx_running = 0;
        }
        jx_send(r, 1);
        return;
    default:
        jx_err(0x20);
        return;
    }
}

int jx_xcp_open(int port, const jx_xcp_segment_t *segments, int n_segments) {
    struct sockaddr_in a;
    socklen_t alen = sizeof a;
    int one = 1;
    int k;
    if (segments == NULL || n_segments < 1 || n_segments > JX_XCP_MAX_SEGMENTS) {
        return -1;
    }
    for (k = 0; k < n_segments; ++k) {
        jx_seg[k] = segments[k];
    }
    jx_n_seg = n_segments;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    jx_listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (jx_listen_fd < 0) {
        return -1;
    }
    setsockopt(jx_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(jx_listen_fd, (struct sockaddr *)&a, sizeof a) != 0
        || listen(jx_listen_fd, 1) != 0
        || getsockname(jx_listen_fd, (struct sockaddr *)&a, &alen) != 0) {
        close(jx_listen_fd);
        jx_listen_fd = -1;
        return -1;
    }
    fprintf(stderr, "xcp %d\n", (int)ntohs(a.sin_port));
    fflush(stderr);
    return 0;
}

/* Whether fd has something to read now (a zero timeout: never blocks). */
static int jx_ready(int fd) {
    fd_set set;
    struct timeval now = {0, 0};
    FD_ZERO(&set);
    FD_SET(fd, &set);
    return select(fd + 1, &set, NULL, NULL, &now) > 0 && FD_ISSET(fd, &set);
}

void jx_xcp_poll(void) {
    if (jx_listen_fd < 0) {
        return;
    }
    if (jx_fd < 0 && jx_ready(jx_listen_fd)) {
        int one = 1;
        jx_fd = accept(jx_listen_fd, NULL, NULL);
        if (jx_fd >= 0) {
            setsockopt(jx_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
#ifdef SO_NOSIGPIPE
            setsockopt(jx_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
            jx_ctr = 0;
            jx_rx_have = 0;
        }
    }
    while (jx_fd >= 0 && jx_ready(jx_fd)) {
        ssize_t got = recv(jx_fd, jx_rx + jx_rx_have, sizeof jx_rx - jx_rx_have, 0);
        if (got <= 0) {
            jx_drop();
            return;
        }
        jx_rx_have += (size_t)got;
        while (jx_rx_have >= 4) {
            unsigned int len = jx_u16(jx_rx);
            if (jx_rx_have < 4 + (size_t)len) {
                break;
            }
            jx_command(jx_rx + 4, len);
            if (jx_fd < 0) {
                return;
            }
            memmove(jx_rx, jx_rx + 4 + len, jx_rx_have - 4 - len);
            jx_rx_have -= 4 + (size_t)len;
        }
    }
}

void jx_xcp_event(void) {
    unsigned char dto[JX_MAX_DTO];
    unsigned int n = 1;
    int i;
    if (!jx_running || jx_fd < 0) {
        return;
    }
    dto[0] = 0; /* PID: the one ODT */
    for (i = 0; i < jx_n_entries; ++i) {
        unsigned char *m = jx_memory(jx_entry_ext[i], jx_entry_addr[i],
                                     jx_entry_size[i], 0);
        if (m == NULL || n + jx_entry_size[i] > JX_MAX_DTO) {
            break;
        }
        memcpy(dto + n, m, jx_entry_size[i]);
        n += jx_entry_size[i];
    }
    jx_send(dto, n);
}

void jx_xcp_close(void) {
    jx_drop();
    if (jx_listen_fd >= 0) {
        close(jx_listen_fd);
    }
    jx_listen_fd = -1;
}
