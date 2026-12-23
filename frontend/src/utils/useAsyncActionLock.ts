import { useState, useRef, useCallback } from 'react';

/**
 * Hook ngăn chặn double-submit và race conditions trong các tác vụ tài chính.
 * Sử dụng synchronous mutex lock (useRef) để chặn các cú click đúp trong vài mili-giây,
 * đồng thời cung cấp trạng thái isSubmitting cho UI phản hồi loading spinner.
 */
export function useAsyncActionLock<T extends (...args: any[]) => Promise<any>>(asyncFn: T) {
  const [isSubmitting, setIsSubmitting] = useState(false);
  const lockRef = useRef(false);

  const execute = useCallback(
    async (...args: Parameters<T>): Promise<ReturnType<T> | undefined> => {
      if (lockRef.current) {
        return undefined;
      }
      lockRef.current = true;
      setIsSubmitting(true);
      try {
        return await asyncFn(...args);
      } finally {
        lockRef.current = false;
        setIsSubmitting(false);
      }
    },
    [asyncFn]
  );

  return { execute, isSubmitting };
}
