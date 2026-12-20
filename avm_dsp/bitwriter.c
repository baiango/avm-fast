/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#include <string.h>
#include <stdlib.h>
#include "avm_dsp/bitwriter.h"

_Thread_local avm_writer_event_buffer *avm_active_event_buffer = NULL;

void avm_writer_event_buffer_reserve(avm_writer_event_buffer *buf,
                                     uint32_t extra) {
  if (buf->oom) return;
  if (buf->count + extra <= buf->capacity) return;
  uint32_t new_cap = buf->capacity ? buf->capacity : 256;
  while (new_cap < buf->count + extra) new_cap *= 2;
  avm_writer_event *const new_events = (avm_writer_event *)realloc(
      buf->events, (size_t)new_cap * sizeof(*new_events));
  if (new_events == NULL) {
    buf->oom = 1;
    return;
  }
  buf->events = new_events;
  buf->capacity = new_cap;
}

void avm_writer_replay_events(avm_writer *w, const avm_writer_event *events,
                              uint32_t count) {
  for (uint32_t i = 0; i < count; ++i) {
    const avm_writer_event *const ev = &events[i];
    switch (ev->kind) {
      case AVM_WRITER_EVENT_SYMBOL:
        avm_write_symbol(w, (int)ev->value, ev->cdf, ev->nsyms);
        break;
      case AVM_WRITER_EVENT_LITERAL:
        avm_write_literal(w, (int)ev->value, ev->bits);
        break;
      case AVM_WRITER_EVENT_BOOL:
        avm_write(w, (int)ev->value, ev->nsyms);
        break;
      default: assert(0); break;
    }
  }
}

void avm_start_encode(avm_writer *w, uint8_t *source) {
  w->buffer = source;
  w->pos = 0;
  w->frame_symbol_count = 0;
  avm_od_ec_enc_init(&w->ec, 62025);
}

int avm_stop_encode(avm_writer *w) {
  int nb_bits;
  uint32_t bytes;
  unsigned char *data;
  data = avm_od_ec_enc_done(&w->ec, &bytes);
  nb_bits = avm_od_ec_enc_tell(&w->ec);
  memcpy(w->buffer, data, bytes);
  w->pos = bytes;
  avm_od_ec_enc_clear(&w->ec);
  return nb_bits;
}
