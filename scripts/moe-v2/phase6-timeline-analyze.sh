#!/usr/bin/env bash

set -euo pipefail
out_dir=${OUT_DIR:-docs/benchmarks/moe-v2/phase6}
trace=${TRACE_CSV:-${out_dir}/timeline_cuda_gpu_trace.csv}
test -r "${trace}"

# Nsight's CUDA GPU trace is a device timestamped interval table. Keep the raw
# table and derive overlap from copy/kernel interval intersections. The report
# has one row per CUDA operation; expert H2D is isolated by the dedicated
# transfer stream, which is the stream with the largest aggregate H2D bytes.
perl -MText::ParseWords -e '
    use strict; use warnings;
    my ($trace, $out) = @ARGV;
    open my $fh, "<", $trace or die "$trace: $!\n";
    my $header = <$fh>; die "empty Nsight trace\n" unless defined $header;
    chomp $header;
    my @h = parse_line(",", 0, $header);
    my %col;
    for my $i (0 .. $#h) {
        $h[$i] =~ s/\s+\([^)]*\)$//;
        $col{$h[$i]} = $i;
    }
    for my $required (qw(Start Duration Strm Name)) { die "missing $required column\n" unless exists $col{$required}; }
    my (@copies, @kernels, %h2d_bytes, %h2d_time);
    while (my $line = <$fh>) {
        chomp $line; next unless length $line;
        my @f = parse_line(",", 0, $line); next unless @f > $col{Duration};
        my ($start, $dur, $stream) = @f[@col{qw(Start Duration Strm)}];
        next unless $start =~ /^-?\d+(?:\.\d+)?$/ && $dur =~ /^\d+(?:\.\d+)?$/;
        my $end = $start + $dur;
        my $src = exists $col{SrcMemKd} ? $f[$col{SrcMemKd}] : "";
        my $dst = exists $col{DstMemKd} ? $f[$col{DstMemKd}] : "";
        my $name = $f[$col{Name}];
        if (($src =~ /Host|Pageable|Pinned/i && $dst =~ /Device/i) ||
                $name =~ /Memcpy.*(?:HtoD|H2D|Host-to-Device)/i) {
            my $bytes = exists $col{Bytes} && $f[$col{Bytes}] =~ /^\d+(?:\.\d+)?$/ ?
                $f[$col{Bytes}] * 1024 * 1024 : 0;
            push @copies, [$start, $end, $stream, $bytes];
            $h2d_bytes{$stream} += $bytes; $h2d_time{$stream} += $dur;
        } elsif ($name !~ /Memcpy|Memset/i) {
            push @kernels, [$start, $end, $stream];
        }
    }
    die "no H2D operations in Nsight trace\n" unless @copies;
    my ($transfer_stream) = sort { $h2d_bytes{$b} <=> $h2d_bytes{$a} } keys %h2d_bytes;
    my @expert = grep { $_->[2] eq $transfer_stream } @copies;
    die "transfer stream has no H2D intervals\n" unless @expert;
    my ($total, $overlap, $bytes) = (0, 0, 0);
    for my $c (@expert) {
        $total += $c->[1] - $c->[0]; $bytes += $c->[3];
        my @segments;
        for my $k (@kernels) {
            next if $k->[2] eq $transfer_stream;
            my $lo = $c->[0] > $k->[0] ? $c->[0] : $k->[0];
            my $hi = $c->[1] < $k->[1] ? $c->[1] : $k->[1];
            push @segments, [$lo, $hi] if $hi > $lo;
        }
        my $covered = 0;
        my ($lo, $hi);
        for my $segment (sort { $a->[0] <=> $b->[0] } @segments) {
            if (!defined $lo) { ($lo, $hi) = @$segment; next; }
            if ($segment->[0] <= $hi) { $hi = $segment->[1] if $segment->[1] > $hi; next; }
            $covered += $hi - $lo; ($lo, $hi) = @$segment;
        }
        $covered += $hi - $lo if defined $lo;
        $overlap += $covered;
    }
    my $ratio = $total > 0 ? $overlap / $total : 0;
    open my $out_fh, ">", $out or die "$out: $!\n";
    printf $out_fh "trace=%s\ntransfer_stream=%s\nexpert_h2d_intervals=%d\nexpert_h2d_bytes=%d\nexpert_h2d_device_time_ns=%.0f\ncopy_kernel_overlap_ns=%.0f\noverlap_ratio=%.9f\n", $trace, $transfer_stream, scalar(@expert), $bytes, $total, $overlap, $ratio;
    die "no measured overlap\n" unless $overlap > 0;
' "${trace}" "${out_dir}/timeline-overlap.txt"
