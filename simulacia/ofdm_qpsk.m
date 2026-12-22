function [ber, numBits] = ofdm_qpsk(EbNo, maxNumErrs, maxNumBits, varargin)
% OFDM_QPSK  OFDM simulacia pre QPSK - v bertool zadajte Function name: ofdm_qpsk
[ber, numBits] = ofdm_core(EbNo, maxNumErrs, maxNumBits, 4, varargin{:});
end
